"""One module that knows which user-level service supervisor this machine has.

WHY THIS MODULE EXISTS
----------------------
Four daemons (mobile, wakes, tunnels, browser bridge) each need the same three
things from the platform: something that starts them at login, something that
restarts them after a crash, and a command that starts/stops/restarts/queries
them. Until this module, that knowledge existed in exactly one place —
``browser_bridge/install.py`` had already learned to guard on the *binary*
rather than on ``sys.platform``, because ``subprocess.run(..., check=False)``
suppresses a non-zero exit status but NOT ``FileNotFoundError`` when the
executable is absent. The other three installers had not, so on a Linux
without systemd (Devuan, Alpine, Void, OpenRC, most containers, WSL2 without
systemd) they raised ``FileNotFoundError`` out of the CLI, and on Windows they
either raised ``AttributeError: os.getuid`` or silently reported "unsupported".

So the discovery, the addressability guards, the unit rendering and the
Windows task plumbing live here once, and each installer keeps only what is
genuinely its own: the argv of its daemon, its log file, its port.

THE THREE SUPERVISORS, AND WHAT "SUPPORTED" MEANS
-------------------------------------------------
* macOS — ``launchctl``, a LaunchAgent plist. Unchanged; ``launchd.py`` is the
  macOS half of this module rather than the only one.
* Linux — ``systemctl --user``, a unit under ``~/.config/systemd/user`` plus
  ``loginctl enable-linger`` so it survives logout.
* Windows — Task Scheduler, registered with ``schtasks.exe`` (present on every
  Windows, no admin rights, no new dependency — deliberately NOT pywin32 and
  deliberately NOT a Windows Service: a Service needs elevation and cannot
  reach the user's session, which is where every one of these daemons runs).

Guard on the BINARY and not on ``sys.platform`` for the same reason
``browser_bridge`` learned to: a platform is not a capability. A Linux box
without systemd has no user supervisor, and saying so is the honest answer.

"SUPPORTED" IS NOT "VERIFIED HERE" — the Windows arm especially. The task
plumbing below is pure rendering plus ``schtasks`` argv; the rendering is unit
tested on every platform, and the *placement* has been exercised on real
systemd (Ubuntu 24.04 in a container, systemd 255) but **not** on Windows,
where this project has no host in this workspace. That distinction is recorded
here rather than papered over: on Windows every ``schtasks`` call is checked
and its stderr reported verbatim, so a wrong guess fails loudly at install
time with Task Scheduler's own words rather than looking installed.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

logger = logging.getLogger(__name__)

#: The three supervisor names this module can answer with. Strings rather than
#: an enum because every caller already branches on the executable's own name
#: and printing it in a message is the common case.
LAUNCHCTL = "launchctl"
SYSTEMCTL = "systemctl"
SCHTASKS = "schtasks"


def supervisor() -> str | None:
    """``"launchctl"``, ``"systemctl"``, ``"schtasks"``, or ``None``.

    Guarding on the BINARY rather than on ``sys.platform`` is the whole point:
    ``subprocess.run(..., check=False)`` suppresses a non-zero exit status but
    NOT ``FileNotFoundError`` when the executable is absent, so a caller that
    skipped this check raised an uncaught traceback out of the CLI on a Linux
    without systemd and on win32. ``None`` is the answer for a platform that
    genuinely cannot supervise a user daemon, and every caller turns it into
    the same refusal (:func:`no_supervisor_error`) rather than a traceback.
    """
    if sys.platform == "darwin" and shutil.which("launchctl"):
        return LAUNCHCTL
    if sys.platform.startswith("linux") and shutil.which("systemctl"):
        return SYSTEMCTL
    if os.name == "nt" and shutil.which("schtasks"):
        return SCHTASKS
    return None


def no_supervisor_error(foreground_command: str) -> str:
    """What to tell a user whose platform has no user-level service supervisor.

    ONE sentence per daemon, naming every supervisor that WOULD work and the
    command that runs the same daemon in the foreground instead. Kept as a
    function rather than one shared string because only the last clause differs
    per daemon, and a daemon that names another daemon's foreground command is
    worse than no message at all.
    """
    return (
        "no supported user service supervisor found (launchctl on macOS, "
        "systemctl --user on Linux, Task Scheduler via schtasks on Windows); "
        f"run `{foreground_command}` in the foreground"
    )


def real_home() -> Path | None:
    """The REAL user's home, or ``None`` when it cannot be determined.

    NOT ``Path.home()``, and that difference is the whole guard below:
    ``Path.home()`` reads ``$HOME`` (``$USERPROFILE`` on Windows), so an
    isolated run would compare its own redirected home against itself and
    conclude it is the real one. On POSIX the answer comes from the passwd
    database, which a redirected environment cannot reach; on Windows there is
    no passwd database and ``Path.home()`` IS the profile, so the answer comes
    from ``USERPROFILE`` — which a test can redirect too, and that is why the
    Windows arm of :func:`unit_is_addressable` requires an explicit opt-in as
    well (see its docstring).
    """
    if os.name != "nt":
        try:
            import pwd

            return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
        except (ImportError, KeyError, OSError, AttributeError):
            # ImportError: no pwd module. AttributeError: no os.getuid. Both are
            # the non-POSIX shape, and both used to escape as a traceback — the
            # `import pwd` sat OUTSIDE the try in the twin this replaces.
            return None
    profile = os.environ.get("USERPROFILE")
    return Path(profile).resolve() if profile else None


def windows_profile_home() -> Path | None:
    """Read the current user's profile from Windows, not mutable environment.

    A redirected USERPROFILE must not turn a scratch home into the identity
    that owns Task Scheduler jobs. CSIDL_PROFILE resolves through the user's
    token, unlike Path.home()/expanduser. Failure refuses ownership; falling
    back to the environment would reopen the very sandbox escape this guards.
    """
    try:
        import ctypes
        from ctypes import wintypes

        shell = getattr(ctypes, "WinDLL")("shell32", use_last_error=True)
        get_folder = shell.SHGetFolderPathW
        get_folder.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
        ]
        get_folder.restype = ctypes.c_long
        buffer = ctypes.create_unicode_buffer(32768)
        if get_folder(None, 0x0028, None, 0, buffer) != 0 or not buffer.value:
            return None
        return Path(buffer.value).resolve()
    except (AttributeError, OSError, ValueError):
        return None


def home_is_the_users() -> bool | None:
    """Whether ``$HOME`` is the REAL user's home — ``None`` when unknowable.

    THE SHARED SPELLING of "a run, not a person" (``real_home``'s docstring is
    the why): one comparison, so the toast gate
    (``tui.notify.desktop_belongs_to_this_process``), the runtime's quiet arm
    (``session.runtime.serving.ServingSessionHandle._announce_completion``),
    the server boot hook (``aida.activation.home_is_the_users``) and the
    migration's log level (``config_migrations.migrate_session_cleanup``)
    cannot drift apart one call site at a time.

    Return contract, chosen so every caller fails OPEN the same way:
    ``None`` means the platform could not answer (no passwd database, or a
    ``$HOME`` that will not resolve) and callers must behave as if this IS the
    user's own session — refusing there would take a feature away on a
    platform we merely cannot interrogate, while every platform that can reach
    a toast has a passwd entry. Defects (``NameError``, ``TypeError``) are NOT
    laundered into that direction and propagate; ``tests/unit/
    test_notification_isolation.py`` pins both halves.
    """
    home = real_home()
    if home is None:
        return None
    try:
        return Path.home().resolve() == home
    except (OSError, RuntimeError):
        return None


def config_lives_in_real_home(config_dir: Path) -> bool:
    """Whether a unit supervising ``config_dir`` would outlive this process.

    CONTAINMENT, not the identity test :func:`unit_is_addressable` uses, and the
    difference is deliberate: the config dir is an ordinary path the user may
    legitimately place anywhere under their home, so only dirs OUTSIDE it are
    the sandbox shape (``/tmp``, a throwaway home). A unit pointed at one of
    those is a live supervised job watching a store that is deleted when the
    sandbox ends.
    """
    home = real_home()
    if home is None:
        return False
    try:
        return Path(config_dir).resolve().is_relative_to(home)
    except (OSError, ValueError):
        return False


def unit_is_addressable(path: Path, parts: Sequence[str]) -> bool:
    """Whether a supervisor call about ``path`` would be about THIS run.

    ``parts`` is the registration path relative to the real home — for systemd
    ``(".config", "systemd", "user", "<unit>.service")``; ``launchd.py`` has had
    the same test for plists since a stray unit was planted in a developer's
    live session pointed at a pytest tmpdir.

    WHY IT IS AN IDENTITY TEST AND NOT A CONTAINMENT TEST. A supervised job
    addresses the CALLING USER's session — ``launchctl`` its ``gui/<uid>``
    domain, ``systemctl --user`` its per-uid instance — whatever ``$HOME`` says.
    A test that patches ``Path.home()`` to a tmpdir would therefore write a
    harmless unit file and then load a REAL unit pointed at a directory that is
    deleted moments later. Comparing the path BUILT from the real home closes
    it: a redirected home produces a different path wherever it points.

    WINDOWS: there is no ``gui/<uid>`` and no passwd database, so the guard is
    weaker by construction — ``Path.home()`` reads ``USERPROFILE``, which a test
    can redirect just as easily as ``HOME``. Task Scheduler also has no
    "address someone else's session" concept (a task registered without ``/RU``
    belongs to the creating user), so the file-less equivalent of the incident
    above is a task registered against a tmpdir by a test run. The guard is
    therefore an explicit opt-in: a redirected profile refuses, and the refusal
    is reported rather than swallowed.
    """
    home = real_home()
    if home is None:
        return False
    try:
        expected = home.joinpath(*parts).resolve()
        actual = Path(path).resolve()
    except (OSError, ValueError):
        return False
    # Identity, so a path inside the real home but NOT the one the real home
    # produces ($TMPDIR under $HOME is not exotic) is still a different unit.
    return actual == expected


# ---------------------------------------------------------------------------
# systemd (Linux user units)
# ---------------------------------------------------------------------------

#: Where a user unit lives, relative to the real home. The unit FILE follows
#: ``$HOME`` while the manager it is loaded into does not, which is exactly why
#: :func:`unit_is_addressable` takes the parts rather than a path.
SYSTEMD_UNIT_DIR = (".config", "systemd", "user")


def systemd_unit_path(unit: str) -> Path:
    """``~/.config/systemd/user/<unit>`` for the CURRENT home (redirectable)."""
    return Path.home().joinpath(*SYSTEMD_UNIT_DIR) / unit


def systemd_unit_is_addressable(unit: str) -> bool:
    """Whether ``systemctl --user`` may be ADDRESSED for ``unit`` from here.

    The file half of an installer stays fully testable under a redirected home;
    the half that reaches the developer's live user manager refuses. See
    :func:`unit_is_addressable` for the incident and the reasoning.
    """
    return unit_is_addressable(systemd_unit_path(unit), (*SYSTEMD_UNIT_DIR, unit))


def systemctl_user(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    """One ``systemctl --user`` call. The caller decides what a failure means."""
    return subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout
    )


def systemd_version() -> int | None:
    """Major version of the running systemd, or ``None`` if it cannot be read.

    ``systemctl --version`` prints e.g. ``systemd 255 (255.4-1ubuntu8.17)``.
    Unknown degrades to "assume old", which is the safe direction: the unit
    stays loadable and the output goes to the journal.
    """
    if not shutil.which("systemctl"):
        return None
    try:
        result = subprocess.run(  # noqa: S603 — fixed argv, no shell
            ["systemctl", "--version"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"systemd\s+(\d+)", result.stdout or "")
    return int(match.group(1)) if match else None


#: ``StandardOutput=append:`` landed in systemd 240 (upstream NEWS; confirmed
#: by the maintainer on systemd-devel). An older systemd does NOT refuse the
#: unit — measured on 255 against a deliberately invalid specifier, it logs
#: "Failed to parse output specifier, ignoring" and starts anyway — so the real
#: cost of emitting it blindly is that the directive is silently dropped, the
#: output goes to the journal, and the product would still be pointing users at
#: a file nothing writes.
MIN_SYSTEMD_APPEND_VERSION = 240


def systemd_writes_log_file() -> bool:
    """Whether this platform's systemd redirects a unit's output to a file.

    ``False`` means the journal is where the output actually went, which is what
    the log-location surfaces must say instead of naming an empty file.
    """
    version = systemd_version()
    return version is not None and version >= MIN_SYSTEMD_APPEND_VERSION


def escape_specifiers(value: str) -> str:
    """Double every ``%`` so systemd reads it literally (systemd.unit(5), "Specifiers").

    systemd expands ``%h``/``%u``/... in almost every directive, quoted or not,
    and a lone ``%`` before an unknown letter makes the line invalid. A store,
    home or log path is user data, so any of them reaching a unit must pass
    through here — directly for directives whose value is taken verbatim (the
    ``append:`` path in :func:`append_redirect_lines`), or via :func:`quoted` for
    the ones that also split on whitespace.
    """
    return value.replace("%", "%%")


def unescape_specifiers(value: str) -> str:
    """Inverse of :func:`escape_specifiers`, for code that reads a unit back."""
    return value.replace("%%", "%")


def quoted(value: str) -> str:
    """Quote one value for systemd's OWN grammar, which is not shell escaping.

    Percent is doubled because unit specifiers expand even inside quoted
    strings; a path or a store with a ``%`` in it would otherwise be silently
    mangled. Hoisted out of ``tunnels.install`` (where it began, for the
    tunnel's unit) once the wakes and mobile arms emitted the same three kinds
    of value unquoted — one spelling, because the failure mode otherwise is
    per-daemon.

    WHY THIS IS NOT COSMETIC, measured on real systemd 255 with the text the
    unquoted arms emitted (a store and an interpreter under a path containing a
    space):

    * ``Environment=LOCAL_OPERATOR_CONFIG_DIR=/home/a b/store`` — systemd logs
      ``Invalid environment assignment, ignoring: b/store`` and keeps the
      variable at its first word, so the supervisor silently watches a
      DIFFERENT store than the one the operator armed the wake in.
    * ``ExecStart=/home/a b/python3 -m …`` — ``Command /home/a is not
      executable: No such file or directory``, a unit that can never start.

    This is the same class that ``_windows_quote`` closes for ``<Command>`` in
    the task XML: an interpreter or store path is user data, and every grammar
    that carries it needs its own escaping rather than a shared guess.
    """
    return '"' + escape_specifiers(value.replace("\\", "\\\\").replace('"', '\\"')) + '"'


def output_redirect_lines(log: Path) -> list[str]:
    """``StandardOutput``/``StandardError`` for ``log``, or ``[]`` when unsupported.

    systemd's default sends a unit's output to the JOURNAL while three product
    surfaces pointed at a log file nothing wrote — an empty directory reads as
    "the daemon produced no output" rather than "look somewhere else".
    """
    if not systemd_writes_log_file():
        return []
    return append_redirect_lines(log)


def append_redirect_lines(log: Path) -> list[str]:
    """The two ``append:`` lines for ``log``, with no systemd version gate.

    ``StandardOutput=append:<path>`` takes the rest of the line as the path —
    no quote removal, so quoting it would put literal ``"`` in the filename,
    and a space is already safe — but it DOES expand specifiers. Measured as
    QA finding Q4 on PR #3069: a config root containing ``%h`` rendered an
    unescaped log path, systemd expanded it to the home directory, and the
    relay died at spawn with ``209/STDOUT``. So the path is percent-escaped and
    nothing else. Split from :func:`output_redirect_lines` because the browser
    bridge applies its own (test-injectable) version gate.
    """
    path = escape_specifiers(str(log))
    return [f"StandardOutput=append:{path}", f"StandardError=append:{path}"]


def systemd_path() -> str:
    """The executable search path every rendered Linux user unit carries.

    A user manager does not inherit the installer's shell PATH: it hands a unit
    its own default (measured on an Amazon Linux node:
    ``/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin``), so the uv the
    official installer puts in ``~/.local/bin`` is invisible to a supervised
    update. User-local bin first, then the system directories the manager's
    default would have supplied (``/bin`` and ``/sbin`` for hosts without a
    merged ``/usr``) — the Linux counterpart of ``relay._launchd_path``.

    DELIBERATELY A FIXED LIST, with no ``os.environ`` input. Every installer
    compares the installed unit to a fresh render by content (the relay's
    ``refresh_unit_if_stale``, the wakes ``ensure_supervisor_installed`` on
    every arm, the browser's ``_systemd_unit_is_current``), so a value copied
    from the caller's PATH made the render depend on WHO rendered it: two
    sessions with different PATHs rewrote and ``daemon-reload``ed the wakes
    unit on every alternation (review round 1, M1), and a caller's activated
    venv, session scratchpad shim or relative entry was frozen into a
    long-lived unit ahead of the system directories. The same reasoning is
    recorded for the wakes LaunchAgent at ``wakes/supervisor.py`` ("a PATH baked
    into the plist render would vary per calling session").

    The cost, accepted: a unit-level ``Environment=PATH=`` overrides any PATH the
    user manager supplies through ``DefaultEnvironment=`` or ``environment.d``,
    so directories configured only there (NixOS profiles, Linuxbrew) are not
    seen by a supervised daemon. Determinism and keeping callers' directories
    out of long-lived units outweigh that; such a host can still add a PATH
    drop-in.
    """
    return os.pathsep.join(
        [
            str(Path.home() / ".local" / "bin"),
            "/usr/local/bin",
            "/usr/local/sbin",
            "/usr/bin",
            "/usr/sbin",
            "/bin",
            "/sbin",
        ]
    )


def render_systemd_unit(
    *,
    description: str,
    exec_start: str,
    after: str | None = None,
    pre_lines: Sequence[str] = (),
    post_lines: Sequence[str] = (),
    restart: str = "on-failure",
    restart_sec: int = 5,
    restart_prevent_exit_status: int | None = None,
    kill_mode: str | None = None,
    oom_score_adjust: int | None = None,
    oom_policy: str | None = None,
    separate_sections: bool = True,
    wanted_by: str = "default.target",
) -> str:
    """A user unit, in the one shape all four daemons emit.

    Pure and parameterised rather than four f-strings, because the parts that
    differ per daemon are exactly three (description, ``ExecStart``, and the
    lines carrying its log/environment) and everything else is the contract:
    ``Restart=on-failure`` so a CLEAN exit stays down (the wake supervisor
    self-retires with exit 0, and a plain ``Restart=always`` would leave it
    spinning against an empty index), ``WantedBy=default.target`` so
    ``enable`` gives start-at-login.

    ``kill_mode`` is emitted only when a daemon names one, so every unit that
    predates the parameter renders byte-identically; the relay is its one
    caller today, and the reasoning for its value lives at the use site
    (``network/relay.render_systemd``) and beside the emit below.

    ``oom_score_adjust`` follows the same rule: emitted only when a daemon names
    one (the relay, today), so every other unit renders byte-identically.

    ``oom_policy`` too (``OOMPolicy=``, systemd 243+). The relay is its one
    caller; why it is ``continue`` lives at ``network/relay.RELAY_OOM_POLICY``.

    ``restart_prevent_exit_status`` too. It is the other half of a
    ``restart="always"`` opt-out from the default above: the status a DELIBERATE
    exit uses, emitted as both ``RestartPreventExitStatus`` (that exit stays
    down) and ``SuccessExitStatus`` (and is recorded as clean rather than as a
    failed unit). The relay is its one caller; the reasoning lives at
    ``network/relay.render_systemd``.

    ``separate_sections=False`` exists for the tunnel unit, whose layout
    predates this function; blank lines between sections are cosmetic to
    systemd, and rewriting a unit that is already correct is the thing worth
    avoiding.
    """
    lines = ["[Unit]", f"Description={description}"]
    if after:
        lines.append(f"After={after}")
    if separate_sections:
        lines.append("")
    lines += ["[Service]", *pre_lines, f"ExecStart={exec_start}", f"Restart={restart}"]
    lines.append(f"RestartSec={restart_sec}")
    if restart_prevent_exit_status is not None:
        status = int(restart_prevent_exit_status)
        lines.append(f"RestartPreventExitStatus={status}")
        lines.append(f"SuccessExitStatus={status}")
    if kill_mode is not None:
        # RESTART-VS-STOP SEMANTICS, stated here so nobody "fixes" the line
        # below into the defect it removes. ``KillMode=process`` kills only the
        # unit's MAIN process; everything else left in its cgroup survives.
        # The relay's children are the device's session runtimes, and
        # systemd's default (``control-group``) made every relay restart kill
        # them — sessions included the command that asked for the restart.
        # Under ``process`` a survivor reparents to ``systemd --user`` and
        # re-attaches at the relay's next start, and the same holds on macOS —
        # because the relay's session-runtime children are spawned DETACHED
        # (``start_new_session=True``/``setsid``), they leave the unit's process
        # group and survive its restart on BOTH platforms. Survival rests on that
        # DETACHMENT, not on launchd abandoning descendants: launchd's default
        # would reap a same-process-group child, and these plists carry no
        # ``AbandonProcessGroup``. That is the concrete meaning of the
        # never-forced rule: the relay's lifecycle never owns session death.
        #
        # DELIBERATELY NO ExecStop/ExecStopPost REAPER, recorded so nobody adds
        # one later: those hooks fire on RESTART too, so a reaper there would
        # kill the runtimes on every refresh — recreating exactly the defect
        # this line removes. A stop/kill leaves the runtimes alive by design;
        # sessions are ended through their own verbs.
        lines.append(f"KillMode={kill_mode}")
    if oom_score_adjust is not None:
        # The value's reasoning lives at the use site (``network/relay.py``'s
        # ``RELAY_OOM_SCORE_ADJUST``): under a USER manager only values at or
        # above the manager's ``oom_score_adj_min`` take effect, and a lower one
        # is dropped by systemd without failing the unit.
        lines.append(f"OOMScoreAdjust={int(oom_score_adjust)}")
    if oom_policy is not None:
        # What the MANAGER does with the unit after the kernel OOM-kills one of
        # its processes; the value's reasoning lives at the use site
        # (``network/relay.py``'s ``RELAY_OOM_POLICY``). A manager older than 243
        # does not know the key and loads the unit anyway ("Unknown key name …,
        # ignoring"), which is also the behaviour it had: it never acted on OOM.
        lines.append(f"OOMPolicy={oom_policy}")
    # THE CLEAN-NODE INCIDENT (2026-10-25): on a fresh Amazon Linux node uv
    # lived in ``~/.local/bin`` and the relay unit inherited the manager's PATH,
    # which lacked it, so the first supervised self-update (``lop network
    # update``) refused with ``[Errno 2] No such file or directory: 'uv'`` until
    # a hand-written drop-in restored the directory. Every unit carries the
    # PATH so each daemon resolves tools the same way. It must stay a
    # deterministic render (see :func:`systemd_path`): the installers'
    # content comparisons turn any caller-dependent byte into a rewrite loop.
    lines += [f"Environment={quoted(f'PATH={systemd_path()}')}", *post_lines]
    if separate_sections:
        lines.append("")
    lines += ["[Install]", f"WantedBy={wanted_by}"]
    return "\n".join([*lines, ""])


def render_systemd_timer(
    *, description: str, unit: str, interval_seconds: int, first_delay_seconds: int = 300
) -> str:
    """The ``.timer`` that re-runs ``unit`` every ``interval_seconds`` of idleness.

    ``OnUnitInactiveSec`` and not ``OnCalendar``: the point is the launchd
    ``StartInterval`` semantic the wake supervisor depends on — re-run the unit
    once it is no longer running, never start a second copy while one is alive.
    ``OnBootSec`` gives a first attempt shortly after login, and systemd's own
    default ``RemainAfterExit``/``Persistent`` behaviour is left alone.
    """
    return "\n".join(
        [
            "[Unit]",
            f"Description={description}",
            "",
            "[Timer]",
            f"OnBootSec={first_delay_seconds}s",
            f"OnUnitInactiveSec={interval_seconds}s",
            f"Unit={unit}",
            "",
            "[Install]",
            "WantedBy=timers.target",
            "",
        ]
    )


#: systemd's message when there is no user D-Bus to talk to — the normal state
#: over plain SSH without lingering.
_NO_BUS_MARKERS = ("Failed to connect to bus", "No medium found", "XDG_RUNTIME_DIR")


def linger_remedy() -> str:
    """The one-sentence fix for "no user manager", with the command spelled out."""
    user = os.environ.get("USER") or "$USER"
    return (
        "systemd has no user session bus for this login (normal over plain "
        "SSH). Enable lingering so the user manager starts at boot and "
        f"survives logout:\n    loginctl enable-linger {user}\n"
    )


def translate_systemctl_error(stderr: str, *, remedy: str | None = None, limit: int = 200) -> str:
    """Name the remedy for the one ``systemctl`` failure users actually hit.

    Users do not discover ``loginctl enable-linger`` on their own, and nothing
    in the message points at it: systemd reports "Failed to connect to bus",
    which reads like a broken machine rather than a login without a user
    manager.

    ``remedy`` is the one part that differs per daemon — each one's recovery is
    its own installer (``lop browser install``, ``lop mobile install``) — so it
    is a parameter rather than a second copy of this diagnosis. ``limit``
    truncates everything else, and is a parameter because the browser bridge's
    surfaces have always shown 300 characters of a non-bus failure.
    """
    text = (stderr or "").strip()
    if is_bus_failure(text):
        base = linger_remedy() if remedy is None else remedy
        return f"{text[:200]}\n\n{base}" if text else base
    return text[:limit]


def is_bus_failure(text: str) -> bool:
    """Whether ``systemctl``'s output is the "no user manager reachable" failure.

    The distinction the status surface depends on: a user manager that cannot be
    REACHED is not a machine with nothing installed, and only one of those two
    is actionable by installing something. Matched on systemd's own strings
    rather than on the exit status, which is non-zero for both.
    """
    return any(marker in (text or "") for marker in _NO_BUS_MARKERS)


def linger_enabled() -> bool:
    """Read durability independently of whether a user service answers now.

    An enabled unit without linger only follows the login session; a successful
    start is not evidence it will survive logout or return after reboot.
    """
    binary = shutil.which("loginctl")
    if binary is None:
        return False
    user = os.environ.get("USER")
    if not user:
        # `getuid` is POSIX-only. This function is reached from the Linux arm,
        # but the cross-platform probe reads every module on Windows and a bare
        # attribute access here is a real import-time hazard if a future caller
        # widens the path. An absent uid is "cannot ask", not a crash.
        getuid = getattr(os, "getuid", None)
        user = str(getuid()) if getuid is not None else ""
    if not user:
        return False
    try:
        result = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "show-user", user, "-p", "Linger"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "Linger=yes" in result.stdout.splitlines()


def enable_linger() -> bool:
    """Best-effort ``loginctl enable-linger``; never fatal to an install.

    Per ``loginctl(1)``, without lingering no user manager is spawned at boot,
    so ``systemctl --user enable --now`` does NOT deliver "survives restarts"
    the way launchd's ``RunAtLoad`` does. Confirmed on systemd 255: with
    lingering disabled, ``systemctl --user`` cannot reach the user manager at
    all ("User ID is not logged in or lingering").
    """
    binary = shutil.which("loginctl")
    if binary is None:
        return False
    user = os.environ.get("USER") or ""
    try:
        result = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "enable-linger", *([user] if user else [])],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Windows: Task Scheduler via schtasks.exe
# ---------------------------------------------------------------------------

#: Task Scheduler imports its XML as UTF-16, and refuses a file that is not.
TASK_XML_ENCODING = "utf-16"

#: ``schtasks`` refuses a restart interval below one minute, and caps the count.
TASK_RESTART_INTERVAL = "PT1M"

#: 255 rather than 999: the value goes into ``<RestartOnFailure><Count>``, whose
#: published type is ``xs:restriction base="xs:unsignedByte" minInclusive=1`` —
#: max 255. The Windows runner accepted the out-of-range 999 (``wake.install``
#: reported ``supervisor: installed`` and then ``running``), so this was latent
#: rather than broken, but a value outside the schema is a documented
#: ``SCHED_E_INVALIDVALUE`` (0x80041318) waiting for a Task Scheduler build that
#: validates, and the intent — "retry as often as the field allows" — is
#: unchanged at the type's own maximum.
TASK_RESTART_COUNT = 255

#: The ONE status word Task Scheduler spells that this code can interpret, and
#: the ones it can interpret as idle. Everything else is reported without a
#: verdict: ``Status`` is localized, and the cost of guessing is asymmetric —
#: a wrong "running" issues a spurious ``/Run``, while a wrong "not running"
#: makes ``mobile.install``'s verification loop unable to ever succeed.
RUNNING_STATUS_WORD = "running"
IDLE_STATUS_WORDS = frozenset({"ready", "disabled"})


def _windows_quote(value: str) -> str:
    """Quote one argv element for a Windows command line.

    Only where it is needed: an unquoted ``-m`` that gained quotes would be
    handed to the interpreter verbatim. Task Scheduler stores the ``<Exec>``
    command and arguments as ONE command line, so a path with a space in it
    (``C:\\Program Files\\...``) must be quoted here or the task starts
    something that does not exist.
    """
    if value and " " not in value and "\t" not in value:
        return value
    return f'"{value}"'


def task_command_line(
    image: str,
    argv: Sequence[str],
    environment: Mapping[str, str] | None = None,
    log: Path | None = None,
) -> tuple[str, str]:
    """``(Command, Arguments)`` for a Task Scheduler ``<Exec>``.

    Task Scheduler has no environment-variable element and no output
    redirection, so a daemon whose unit carries either (the wake supervisor and
    the tunnel record ``LOCAL_OPERATOR_CONFIG_DIR``; every daemon logs to a file
    the other two platforms' supervisors create) is started through ``cmd.exe``
    with a ``set`` prefix and/or a ``>>`` redirect. ``cmd /c`` is the documented
    way to run a batch file AND the way to give one process an environment and a
    redirected log, and the quoting is the one form that survives ``cmd``'s own
    "strip the first and last quote" rule: the command line begins with ``set``
    (or with the quoted image, which is already the shape cmd leaves alone), not
    with a leading quote that wraps the whole line.

    ``2>&1`` AFTER ``>>`` on purpose: the second redirect then duplicates the
    file handle, so stderr joins stdout in the log rather than the console.
    """
    command_line = " ".join([_windows_quote(image), *(_windows_quote(a) for a in argv)])
    if log is not None:
        # The redirect belongs to the SHELL, not to the program: it must be part
        # of the cmd.exe command line.
        log.parent.mkdir(parents=True, exist_ok=True)
        command_line = f'{command_line} >> "{log}" 2>&1'
    if not environment:
        if log is None:
            return image, " ".join(_windows_quote(a) for a in argv)
        shell = os.environ.get("SystemRoot", r"C:\Windows")
        return f"{shell}\\System32\\cmd.exe", f"/c {_for_cmd_c(command_line)}"
    shell = os.environ.get("SystemRoot", r"C:\Windows")
    assignments = " && ".join(f'set "{key}={value}"' for key, value in environment.items())
    # NOT wrapped: `cmd`'s quote-stripping rule only fires when the line BEGINS
    # with a quote, and this one begins with `set`.
    return f"{shell}\\System32\\cmd.exe", f"/c {assignments} && {command_line}"


def _for_cmd_c(command_line: str) -> str:
    """``command_line`` safe as the argument of ``cmd /c``.

    ``cmd /c`` strips the FIRST and LAST quote character of its argument when
    that argument begins with a quote (its documented legacy behaviour), which
    would eat the opening quote of a quoted program path and the closing quote
    of the log path. Wrapping the whole line in one more pair is the standard
    counter: the outer pair is what gets stripped, and the inner quoting
    survives — the case that matters is an interpreter under ``C:\\Program
    Files``.
    """
    return command_line if not command_line.startswith('"') else f'"{command_line}"'


def render_task_xml(
    *,
    description: str,
    image: str,
    argv: Sequence[str],
    environment: Mapping[str, str] | None = None,
    log: Path | None = None,
    interval_minutes: int | None = None,
    user_id: str | None = None,
    hidden: bool = False,
) -> str:
    """The Task Scheduler definition for one daemon, as XML.

    WHY XML AND NOT ``schtasks`` SWITCHES. ``/SC ONLOGON /RL LIMITED`` covers
    start-at-login, but the switch form has no way to ask for restart-on-failure
    — the analogue of launchd's ``KeepAlive{SuccessfulExit:false}``, which is
    the whole reason a supervised daemon is worth having. That setting exists
    only in the task XML, so the installer writes one and registers it with
    ``schtasks /Create /XML``.

    ``IgnoreNew`` and not ``Parallel`` mirrors the measured launchd behaviour
    the wake supervisor depends on: launchd does NOT start a second instance
    while the job runs.

    ``RunLevel`` is LeastPrivilege and the trigger is a plain logon trigger: no
    elevation, no password, no ``/RU SYSTEM``. A Windows Service was the other
    candidate and is deliberately rejected — it needs admin to install and
    cannot reach the user's session, which is where these daemons live.
    """
    command, arguments = task_command_line(image, argv, environment, log)
    triggers = ["      <LogonTrigger>", "        <Enabled>true</Enabled>"]
    if user_id:
        triggers.append(f"        <UserId>{escape(user_id)}</UserId>")
    triggers.append("      </LogonTrigger>")
    if interval_minutes is not None:
        # The launchd StartInterval analogue: the only repair that needs no live
        # caller, which is what closes "an armed wake on a machine where nothing
        # is running to fire it".
        triggers += [
            "      <CalendarTrigger>",
            "        <StartBoundary>2026-01-01T00:00:00</StartBoundary>",
            "        <Enabled>true</Enabled>",
            "        <Repetition>",
            f"          <Interval>PT{int(interval_minutes)}M</Interval>",
            "          <StopAtDurationEnd>false</StopAtDurationEnd>",
            "        </Repetition>",
            "        <ScheduleByDay>",
            "          <DaysInterval>1</DaysInterval>",
            "        </ScheduleByDay>",
            "      </CalendarTrigger>",
        ]
    principal = []
    if user_id:
        principal.append(f"      <UserId>{escape(user_id)}</UserId>")
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <RegistrationInfo>\n"
        f"    <Description>{escape(description)}</Description>\n"
        "  </RegistrationInfo>\n"
        "  <Triggers>\n" + "\n".join(triggers) + "\n  </Triggers>\n"
        "  <Principals>\n"
        '    <Principal id="Author">\n'
        + "".join(f"{line}\n" for line in principal)
        + "      <LogonType>InteractiveToken</LogonType>\n"
        "      <RunLevel>LeastPrivilege</RunLevel>\n"
        "    </Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <AllowHardTerminate>true</AllowHardTerminate>\n"
        "    <StartWhenAvailable>true</StartWhenAvailable>\n"
        "    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n"
        "    <IdleSettings>\n"
        "      <StopOnIdleEnd>false</StopOnIdleEnd>\n"
        "      <RestartOnIdle>false</RestartOnIdle>\n"
        "    </IdleSettings>\n"
        "    <AllowStartOnDemand>true</AllowStartOnDemand>\n"
        "    <Enabled>true</Enabled>\n"
        f"    <Hidden>{'true' if hidden else 'false'}</Hidden>\n"
        "    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n"
        "    <WakeToRun>false</WakeToRun>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <Priority>7</Priority>\n"
        "    <RestartOnFailure>\n"
        f"      <Interval>{TASK_RESTART_INTERVAL}</Interval>\n"
        f"      <Count>{TASK_RESTART_COUNT}</Count>\n"
        "    </RestartOnFailure>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{escape(command)}</Command>\n"
        f"      <Arguments>{escape(arguments)}</Arguments>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def task_scheduler_is_addressable(config_dir: Path) -> bool:
    """Whether ``schtasks`` may be ADDRESSED for ``config_dir`` from here.

    The Windows half of :func:`unit_is_addressable`, and WEAKER than it by
    construction — stated rather than glossed: Task Scheduler has no "address
    another user's session" concept (a task registered without ``/RU`` belongs
    to the creating user and is invisible to everyone else), and there is no
    passwd database to compare a home against, only ``USERPROFILE``, which a
    test can redirect exactly as easily as ``HOME``. What IS enforced is the
    part that is decidable here: the store must live under the real profile, so
    a sandbox store (``/tmp/...``, ``C:\\Temp\\...``) is refused the way a
    sandbox store is refused on macOS. A test that redirects ``USERPROFILE`` and
    then really calls ``schtasks`` sits outside what this can detect, which is
    why every test of the task arm patches the runner.
    """
    if os.name != "nt":
        return False
    return config_lives_in_real_home(config_dir)


def current_user_id() -> str | None:
    """``DOMAIN\\user`` for the logon trigger, or ``None`` when unknown.

    Best-effort on purpose: Task Scheduler defaults an unqualified logon
    trigger to the creating user, so an unknown user id is a missing
    refinement rather than a failure.
    """
    user = os.environ.get("USERNAME")
    if not user:
        return None
    domain = os.environ.get("USERDOMAIN")
    return f"{domain}\\{user}" if domain else user


def schtasks(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    """One ``schtasks.exe`` call. The caller decides what a failure means."""
    return subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["schtasks", *args], capture_output=True, text=True, timeout=timeout
    )


#: Bound once at import so ``_run_windows_command`` can tell the unpatched
#: default apart from a test's patched ``supervisors.schtasks`` runner.
_default_schtasks = schtasks


def task_run_args(name: str) -> list[str]:
    return ["/Run", "/TN", name]


def task_end_args(name: str) -> list[str]:
    return ["/End", "/TN", name]


def task_delete_args(name: str) -> list[str]:
    return ["/Delete", "/TN", name, "/F"]


def task_query_args(name: str) -> list[str]:
    """``/FO CSV`` and not ``/FO LIST /V``: see :func:`task_state`.

    CSV's COLUMN ORDER is fixed by the format, which is what makes the status
    field findable without matching a localized label. ``/V`` is dropped with
    it — the verbose form adds columns this code never reads, and every extra
    column is another positional assumption.
    """
    return ["/Query", "/TN", name, "/FO", "CSV"]


def task_create_args(name: str, xml_path: Path) -> list[str]:
    """``schtasks /Create`` from an XML file, replacing any existing task of the same name."""
    return ["/Create", "/TN", name, "/XML", str(xml_path), "/F"]


def create_task(
    name: str, xml: str, *, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None
) -> tuple[bool, str]:
    """Register ``name`` from ``xml``; ``(ok, detail)`` with schtasks' own words.

    The XML goes through a temporary file because ``schtasks`` has no stdin
    form, and it is written as UTF-16 because that is what Task Scheduler
    imports — a UTF-8 file is rejected. Always ``/F``: an install is idempotent,
    and a stale task from an older build must be replaced rather than shadowed.

    ``runner`` is the caller's own ``schtasks`` seam (default :func:`schtasks`),
    so an installer that routes every supervisor call through one patchable
    name — the bridge connector's ``install._schtasks`` — keeps that property
    for the three helpers below instead of reimplementing them.
    """
    run = runner or schtasks
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".xml", encoding=TASK_XML_ENCODING, delete=False
        ) as handle:
            handle.write(xml)
            path = Path(handle.name)
    except OSError as exc:
        return False, f"could not write the task definition: {exc}"
    try:
        result = run(*task_create_args(name, path))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"schtasks could not be run: {exc}"
    finally:
        path.unlink(missing_ok=True)
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        return False, detail[:300] or f"schtasks exited {result.returncode}"
    return True, "registered"


def delete_task(
    name: str, *, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None
) -> tuple[bool, str]:
    """Remove ``name``; an absent task is success, not an error.

    ``runner``: see :func:`create_task`.
    """
    try:
        result = (runner or schtasks)(*task_delete_args(name))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"schtasks could not be run: {exc}"
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        if "cannot find" in detail.lower() or "not find" in detail.lower():
            return True, "no such task"
        return False, detail[:300] or f"schtasks exited {result.returncode}"
    return True, "deleted"


def _csv_status_field(stdout: str) -> str | None:
    """The Status column of a ``schtasks /FO CSV`` body, found by POSITION.

    The DATA row is identified structurally rather than by text: its first
    field is the task's full path, which always starts with the root backslash,
    while the header's first field is the localized word for "TaskName". A
    locale therefore changes what the words SAY and nothing about where the
    field is — which is the whole reason this is not a ``"status:"`` match.
    """
    try:
        rows = [row for row in csv.reader(stdout.splitlines()) if row]
    except csv.Error:  # pragma: no cover - malformed quoting is not a status
        return None
    for row in reversed(rows):
        if len(row) >= 2 and row[0].startswith("\\"):
            return row[-1].strip()
    return None


def task_state(
    name: str, *, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None
) -> tuple[bool, bool | None, str]:
    """``(registered, running, detail)`` for ``name``, from one ``schtasks`` call.

    One call and not a query plus a probe: this runs on the wake persist path
    (through ``ensure_supervisor_installed``), so a second subprocess would be a
    cost paid by every scheduling operation.

    ``running`` is a TRI-STATE, and the ``None`` is the point. The status is a
    WORD Task Scheduler localizes (English "Running", German "Wird
    ausgeführt", Japanese "実行中"), so a parser that answers a definite
    ``False`` for anything it does not recognise reports "registered but not
    running" for a task that IS running. That was not theoretical: the wake
    installer then issues a needless ``/Run``, and ``mobile.install``'s shared
    20-second verification loop — which requires this to be true before it will
    report success — could never pass, so a daemon that was up and serving was
    reported as "daemon did not come up healthy". ``None`` says "registered,
    and I could not read the state", which is the honest answer and is what the
    callers that can act on it already have a branch for
    (:attr:`local_operator.wakes.install.SupervisorState.verifiable`).
    """
    # ``runner``: see :func:`create_task`.
    try:
        result = (runner or schtasks)(*task_query_args(name))
    except (OSError, subprocess.SubprocessError) as exc:
        return False, False, f"schtasks could not be run: {exc}"
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        return False, False, detail[:200] or "not registered"
    status = _csv_status_field(result.stdout or "")
    if not status:
        # Registered (the query succeeded) but the body carried no status field
        # at all: an unparseable answer, reported as such rather than as "not
        # running". Only a POSITIVELY recognised word may say either way.
        return True, None, "registered; the status field could not be read"
    if status.lower() == RUNNING_STATUS_WORD:
        return True, True, status
    # Any other word — "Ready", or the same state spelled in another locale —
    # is reported with its own text and no verdict, because this cannot tell
    # "idle" from "running, in a language I do not read".
    return True, False if status.lower() in IDLE_STATUS_WORDS else None, status


#: Bounded production budgets for Windows stop/start verification. Tests pass
#: tiny intervals and an injected clock/sleep (or monkeypatch ``time.sleep`` and
#: ``time.monotonic``) so no unit test ever sleeps for real.
TASK_STOP_TIMEOUT_S = 20.0
TASK_START_TIMEOUT_S = 20.0
TASK_POLL_INTERVAL_S = 0.25


@dataclass(frozen=True)
class TaskDaemonIdentity:
    """How to recognise ONE daemon's Windows processes without locale strings.

    ``module`` is the ``-m`` module token (e.g. ``local_operator.mobile.service``).
    It appears in BOTH the ``cmd.exe /c ...`` wrapper's command line and the
    child interpreter's command line, so one matcher finds a surviving wrapper
    and an orphaned child alike. ``port`` narrows on ``--port <port>``; pass
    ``config_dir`` ONLY for daemons whose argv carries ``--config-dir`` —
    ``LOCAL_OPERATOR_CONFIG_DIR`` set by the wrapper's ``set`` is in the child's
    ENVIRONMENT and never in ``Win32_Process.CommandLine``.

    ``kill_tree=False`` is for daemons whose systemd unit sets
    ``KillMode=process`` (team-bridge connector, wakes): their detached session
    runtimes must survive a stop, so ``taskkill`` must NOT walk ``/T`` on them.
    ``pid_file`` (optional JSON carrying ``{"pid": N}``, e.g. mobile's
    ``daemon-limits.json``) only NOMINATES extra candidate pids; a candidate is
    matched against ``_matches_identity`` on its live command line before it
    can ever be killed, so a stale or reused pid never kills a stranger.
    """

    module: str
    port: int | None = None
    config_dir: Path | None = None
    kill_tree: bool = True
    pid_file: Path | None = None


@dataclass(frozen=True)
class WindowsProcess:
    pid: int
    name: str
    command_line: str
    parent_pid: int | None = None


@dataclass(frozen=True)
class TaskActionOutcome:
    """Outcome of a shared schtasks stop/start/restart.

    ``detail`` is the human-readable error on failure (empty on success).
    ``pids`` carries the verified daemon pids after a successful start or
    restart (empty off Windows, where no process scan is performed).
    """

    ok: bool
    detail: str = ""
    pids: tuple[int, ...] = ()


@dataclass(frozen=True)
class _TaskSchedulerInfo:
    last_task_result: int | None
    state: int | None
    last_run_time_ms: int | None


def _on_windows() -> bool:
    """Native Windows (``os.name == "nt"``) as a patchable seam.

    Patching ``os.name`` itself in a POSIX test makes ``pathlib`` build
    ``WindowsPath`` objects; tests patch this seam instead so paths stay POSIX
    while exercising the real Windows code path.
    """
    return os.name == "nt"


def _powershell_exe() -> str:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    bundled = os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    if os.path.isfile(bundled):
        return bundled
    return shutil.which("powershell") or bundled


def _taskkill_exe() -> str:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    # SystemRoot-anchored, never bare PATH: a hijacked PATH must not redirect a kill.
    return os.path.join(root, "System32", "taskkill.exe")


def _run_windows_command(
    argv: Sequence[str],
    timeout: float = 20.0,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> subprocess.CompletedProcess[str]:
    """One Windows helper process (PowerShell/taskkill), windowless.

    When a caller supplies ``runner`` (a test seam, or connector's ``_schtasks``),
    OS tool argv is dispatched through that SAME ``runner`` so one patch point
    intercepts every external command. Only an absent runner or the default
    ``schtasks`` function itself reaches real ``subprocess.run``.
    """
    effective = runner
    if effective is None and schtasks is not _default_schtasks:
        # A test patched module-level supervisors.schtasks: route helper OS
        # commands through that patched seam too, never real PowerShell/taskkill.
        effective = schtasks
    if effective is not None and effective is not _default_schtasks:
        try:
            return effective(*argv)
        except (OSError, subprocess.SubprocessError) as exc:
            return subprocess.CompletedProcess(list(argv), 1, "", str(exc))
    flags: dict[str, object] = {}
    if _on_windows():
        flags["creationflags"] = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    try:
        return subprocess.run(  # noqa: S603 — fixed argv, no shell
            list(argv),
            capture_output=True,
            # utf-8-sig strips a leading BOM if Windows PowerShell emits one;
            # BOM-less UTF-8 decodes identically.
            text=True,
            encoding="utf-8-sig",
            errors="replace",
            timeout=timeout,
            check=False,
            **flags,  # type: ignore[arg-type]
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(list(argv), 1, "", str(exc))


def _ps_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _recorded_candidate_pids(pid_file: Path | None) -> list[int]:
    if pid_file is None:
        return []
    try:
        data = json.loads(Path(pid_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    pid = data.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        return [pid]
    return []


def _query_windows_processes(
    identity: TaskDaemonIdentity,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[WindowsProcess] | None:
    """Matching-module and pidfile-nominated processes from CIM; None if unreadable.

    Uses ``Get-CimInstance Win32_Process`` with invariant property names and JSON
    output rather than ``tasklist`` text labels, which are localized. Selection
    here is only a coarse fetch filter: ``_matches_identity`` re-verifies every
    candidate's command line in Python before any kill.
    """
    extra = ",".join(str(pid) for pid in _recorded_candidate_pids(identity.pid_file))
    script = (
        "$OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        f"$m = {_ps_literal(identity.module)}; "
        f"$extra = @({extra}); "
        "$rows = @(Get-CimInstance -ClassName Win32_Process -ErrorAction Stop | "
        "Where-Object { ($_.CommandLine -and $_.CommandLine.Contains($m)) "
        "-or ($extra -contains $_.ProcessId) } | "
        "ForEach-Object { [PSCustomObject]@{ "
        "ProcessId = [int]$_.ProcessId; "
        "ParentProcessId = [int]$_.ParentProcessId; "
        "Name = [string]$_.Name; "
        "CommandLine = [string]$_.CommandLine } }); "
        "ConvertTo-Json -InputObject $rows -Compress"
    )
    result = _run_windows_command(
        [
            _powershell_exe(),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ],
        timeout=15.0,
        runner=runner,
    )
    if result.returncode != 0:
        return None
    body = (result.stdout or "").lstrip("\ufeff").strip()
    if not body:
        return []
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if isinstance(data, dict):
        items: list[object] = [data]
    elif isinstance(data, list):
        items = data
    else:
        return []
    procs: list[WindowsProcess] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_pid = item.get("ProcessId")
        if not isinstance(raw_pid, (int, str)) or isinstance(raw_pid, bool):
            continue
        try:
            pid = int(raw_pid)
        except ValueError:
            continue
        if pid <= 0:
            continue
        raw_parent = item.get("ParentProcessId")
        parent: int | None = None
        if isinstance(raw_parent, (int, str)) and not isinstance(raw_parent, bool):
            try:
                parent = int(raw_parent)
            except ValueError:
                parent = None
        procs.append(
            WindowsProcess(
                pid=pid,
                name=str(item.get("Name") or ""),
                command_line=str(item.get("CommandLine") or ""),
                parent_pid=parent,
            )
        )
    return procs


def _normalize_win_path(value: str) -> str:
    norm = value.strip().strip('"').replace("/", "\\")
    while "\\\\" in norm:
        norm = norm.replace("\\\\", "\\")
    return norm.rstrip("\\").casefold()


def _matches_identity(proc: WindowsProcess, identity: TaskDaemonIdentity) -> bool:
    """True only when ``proc`` is verifiably THIS daemon (never a reused pid)."""
    if proc.pid <= 0 or proc.pid == os.getpid():
        return False
    cmd = proc.command_line
    if not cmd or identity.module not in cmd:
        return False
    image = (proc.name or "").strip().replace("/", "\\").rsplit("\\", 1)[-1].casefold()
    # Interpreters and the cmd.exe wrapper only. Rejects e.g. a notepad.exe whose
    # recycled pid came from daemon-limits.json or that opened a file named after
    # the module. Empty name (partial test double) falls back to cmdline match.
    if image and image != "cmd.exe" and not image.startswith("python"):
        return False
    if identity.port is not None:
        pattern = rf'--port(?:\s+|=)"?{int(identity.port)}"?(?=\s|$|")'
        if not re.search(pattern, cmd):
            return False
    if identity.config_dir is not None:
        want = _normalize_win_path(str(identity.config_dir))
        matched = False
        for m in re.finditer(r'--config-dir(?:\s+|=)(?:"([^"]+)"|([^\s"]+))', cmd):
            value = m.group(1) or m.group(2) or ""
            if value and _normalize_win_path(value) == want:
                matched = True
                break
        if not matched and f"local_operator_config_dir={want}" not in _normalize_win_path(cmd):
            return False
    return True


def _terminate_windows_pid(
    pid: int,
    *,
    kill_tree: bool,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    argv = [_taskkill_exe(), "/PID", str(pid)]
    if kill_tree:
        argv.append("/T")
    argv.append("/F")
    # A pythonw daemon started without a console ignores WM_CLOSE, so /F is what
    # actually stops it; rc is advisory because a concurrent exit yields 128.
    result = _run_windows_command(argv, timeout=15.0, runner=runner)
    return result.returncode == 0


def _query_task_info(
    name: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> _TaskSchedulerInfo | None:
    """``LastTaskResult`` / ``State`` / ``LastRunTime`` via CIM cmdlet properties.

    ``schtasks /Query /V /FO LIST`` labels ("Last Result:", German "Letztes
    Ergebnis:") are localized; ``Get-ScheduledTaskInfo`` property names and
    numeric ``State`` values are invariant across display languages.
    """
    target = _ps_literal(name)
    script = (
        "$OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        f"$t = Get-ScheduledTask -TaskName {target} -TaskPath '\\' -ErrorAction Stop; "
        f"$i = Get-ScheduledTaskInfo -TaskName {target} -TaskPath '\\' -ErrorAction Stop; "
        "$lr = $null; if ($null -ne $i.LastRunTime) { "
        "$lr = [int64]([DateTimeOffset]$i.LastRunTime).ToUnixTimeMilliseconds() }; "
        "$obj = [PSCustomObject]@{ LastTaskResult = [int64]$i.LastTaskResult; "
        "State = [int]$t.State; LastRunTimeMs = $lr }; "
        "ConvertTo-Json -InputObject $obj -Compress"
    )
    result = _run_windows_command(
        [
            _powershell_exe(),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ],
        timeout=15.0,
        runner=runner,
    )
    body = (result.stdout or "").lstrip("\ufeff").strip()
    if result.returncode != 0 or not body:
        return None
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    def _opt_int(key: str) -> int | None:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            return None
        try:
            return int(value)
        except ValueError:
            return None

    return _TaskSchedulerInfo(
        last_task_result=_opt_int("LastTaskResult"),
        state=_opt_int("State"),
        last_run_time_ms=_opt_int("LastRunTimeMs"),
    )


def _is_scheduler_success_result(code: int) -> bool:
    """0 or any SCHED_S_* success/informational HRESULT (0x000413xx family).

    ``LastTaskResult`` is NOT only process exit codes: a running task reports
    0x41301 (SCHED_S_TASK_RUNNING), an unrun task 0x41303, and a task just stopped
    by ``schtasks /End`` 0x41306 (SCHED_S_TASK_TERMINATED). Treating those as
    failures would fail every healthy restart. All SCHED_S_* codes carry
    facility 4 with severity 0 (high word 0x0004); SCHED_E_* are 0x8004xxxx.
    """
    unsigned = code & 0xFFFFFFFF
    return unsigned == 0 or (unsigned & 0xFFFF0000) == 0x00040000


def _format_last_result(code: int | None) -> str:
    if code is None:
        return "unknown"
    unsigned = code & 0xFFFFFFFF
    signed = unsigned - 0x100000000 if unsigned > 0x7FFFFFFF else unsigned
    return f"{signed} (0x{unsigned:x})"


def _schtasks_detail(result: subprocess.CompletedProcess[str], fallback: str) -> str:
    detail = ((result.stderr or result.stdout) or "").strip()
    return detail[:300] or fallback


def stop_task(
    name: str,
    *,
    identity: TaskDaemonIdentity,
    log_hint: str = "",
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ignore_end_failure: bool = False,
    timeout: float = TASK_STOP_TIMEOUT_S,
    interval: float = TASK_POLL_INTERVAL_S,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> TaskActionOutcome:
    """Stop scheduled task ``name`` AND its daemon process tree on Windows.

    WHY ``/End`` ALONE IS NOT A STOP (#6084). Our task actions are
    ``cmd.exe /c set ... && python.exe -m ... >> log 2>&1``. ``schtasks /End``
    ends only the tracked ``cmd.exe`` wrapper; the Python daemon survives as an
    orphan still holding ``mobile.log`` (opened by ``>>`` without shared write)
    and its port. A following ``/Run`` then starts a new ``cmd.exe`` whose
    redirect cannot open the locked log, so ``cmd.exe`` exits 1
    (``LastTaskResult = 1``) while ``schtasks /Run`` itself returns 0.

    On Windows this issues ``/End`` (still required so Task Scheduler drops the
    running instance), then finds daemon processes whose command line matches
    ``identity``, ``taskkill``s them (``/T /F`` only when ``identity.kill_tree``),
    and polls on a BOUNDED deadline until both the matching processes are gone
    and Task Scheduler no longer reports the task positively Running. It never
    kills a pid from a pidfile without re-checking that pid's command line.

    Off Windows only ``/End`` is issued, with the legacy exit-code contract.
    ``ignore_end_failure=True`` is for uninstall paths whose legacy behaviour
    ignored ``/End``'s exit code before ``/Delete``; on Windows process
    termination and exit verification still run in full.
    """
    run = runner or schtasks
    sleep_fn = sleep or time.sleep
    clock = monotonic or time.monotonic

    end_error = ""
    ended: subprocess.CompletedProcess[str] | None = None
    try:
        ended = run(*task_end_args(name))
    except (OSError, subprocess.SubprocessError) as exc:
        end_error = f"schtasks could not be run: {exc}"

    if not _on_windows():
        if ignore_end_failure:
            return TaskActionOutcome(True, "")
        if ended is None:
            return TaskActionOutcome(False, end_error or "schtasks could not stop it")
        if ended.returncode:
            detail = ((ended.stderr or ended.stdout) or "").strip()
            # Legacy non-Windows behaviour for simulated schtasks callers.
            if "running" not in detail.lower():
                return TaskActionOutcome(False, detail[:300] or "schtasks could not stop it")
        return TaskActionOutcome(True, "")

    deadline = clock() + max(0.0, timeout)
    last_kill_at: dict[int, float] = {}
    rekill_after = max(0.5, interval * 2)
    while True:
        procs = _query_windows_processes(identity, runner=run)
        matching: list[WindowsProcess] = []
        if procs is not None:
            matching = [p for p in procs if _matches_identity(p, identity)]
            now = clock()
            for proc in matching:
                previous = last_kill_at.get(proc.pid)
                if previous is None or now - previous >= rekill_after:
                    _terminate_windows_pid(proc.pid, kill_tree=identity.kill_tree, runner=run)
                    last_kill_at[proc.pid] = now

        info: _TaskSchedulerInfo | None = None
        if procs is not None and not matching:
            # Fail closed (M1): procs is None means the process table could NOT
            # be read -- absence of evidence is never proof of exit.
            #
            # Locale-free numeric State (M2): task_state's Status word returns
            # None on German "Wird ausgefuehrt" while Task Scheduler still marks
            # the task Running and IgnoreNew swallows /Run. Only TASK_STATE_
            # DISABLED (1) or TASK_STATE_READY (3) proves the task idle.
            info = _query_task_info(name, runner=run)
            if info is not None and info.state in (1, 3):
                return TaskActionOutcome(True, "")
            # Only /Query's exit code (`registered`) is locale-independent:
            # an unregistered task has no Running flag for IgnoreNew to honour.
            registered, _running, _qdetail = task_state(name, runner=run)
            if not registered:
                return TaskActionOutcome(True, "")

        if clock() >= deadline:
            if procs is None:
                reason = "could not read Windows process table to verify daemon exit"
            elif matching:
                pids = ", ".join(str(p.pid) for p in sorted(matching, key=lambda p: p.pid))
                reason = f"daemon process(es) still running (pid {pids})"
            elif info is not None and info.state is not None:
                reason = f"Task Scheduler still has task in state {info.state} after /End"
            else:
                reason = "could not verify Task Scheduler state is idle after /End"
            suffix = ""
            if ended is not None and ended.returncode:
                raw = ((ended.stderr or ended.stdout) or "").strip()
                if raw:
                    suffix = f"; /End: {raw[:120]}"
            elif end_error:
                suffix = f"; {end_error[:120]}"
            return TaskActionOutcome(
                False, _with_log_hint(f"could not stop task {name}: {reason}{suffix}", log_hint)
            )
        sleep_fn(max(0.01, interval))


def start_task(
    name: str,
    *,
    identity: TaskDaemonIdentity,
    log_hint: str = "",
    exclude_pids: Sequence[int] = (),
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout: float = TASK_START_TIMEOUT_S,
    interval: float = TASK_POLL_INTERVAL_S,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> TaskActionOutcome:
    """Run task ``name`` and (on Windows) verify a real daemon came up.

    ``schtasks /Run`` returning 0 only proves Task Scheduler ACCEPTED the request
    -- ``/Run`` returns asynchronously before ``cmd.exe`` opens the log redirect.
    On Windows this polls until a matching daemon process (excluding
    ``exclude_pids`` -- the pre-restart pids) is alive, failing fast when the new
    run finishes with a failing ``LastTaskResult`` (e.g. 1 from a locked-log
    redirect), and failing at the bounded timeout otherwise. Off Windows only
    ``/Run`` is issued, preserving the legacy return contract.
    """
    run = runner or schtasks
    sleep_fn = sleep or time.sleep
    clock = monotonic or time.monotonic
    windows = _on_windows()

    before_info: _TaskSchedulerInfo | None = None
    if windows:
        # Captured BEFORE /Run so LastRunTime/LastTaskResult deltas describe THIS
        # run, not a stale failure from an earlier attempt (e.g. a previous 1).
        before_info = _query_task_info(name, runner=run)

    try:
        started = run(*task_run_args(name))
    except (OSError, subprocess.SubprocessError) as exc:
        return TaskActionOutcome(False, f"schtasks could not be run: {exc}"[:300])

    if not windows:
        if started.returncode:
            return TaskActionOutcome(
                False, _schtasks_detail(started, "schtasks could not start the task")
            )
        return TaskActionOutcome(True, "")

    if started.returncode:
        return TaskActionOutcome(
            False, _schtasks_detail(started, "schtasks could not start the task")
        )

    excluded = {pid for pid in exclude_pids if pid > 0}
    started_at = clock()
    deadline = clock() + max(0.0, timeout)
    saw_running = False
    retried_run = False
    last_info: _TaskSchedulerInfo | None = before_info

    while True:
        procs = _query_windows_processes(identity, runner=run)
        if procs is not None:
            # Only the daemon worker itself (not the transient cmd.exe wrapper)
            # proves Python launched: cmd.exe can still exit 1 right after a
            # failed redirect or immediate child exit.
            alive = sorted(
                {
                    p.pid
                    for p in procs
                    if p.pid not in excluded
                    and _matches_identity(p, identity)
                    and _is_daemon_worker(p)
                }
            )
            if alive:
                return TaskActionOutcome(True, "", tuple(alive))

        # No live matching daemon yet: consult LastTaskResult (invariant numeric
        # property) to fail fast on a run that already exited non-zero.
        info = _query_task_info(name, runner=run)
        if info is not None:
            last_info = info
            # TASK_STATE_RUNNING = 4 in the taskScheduler schema enum.
            if info.state == 4:
                saw_running = True
            # Defense in depth against a swallowed /Run: LastTaskResult is
            # SCHED_S_TASK_TERMINATED (0x41306) and LastRunTime never advanced,
            # meaning /Run was ignored (IgnoreNew) rather than run and exited.
            # Retry /Run ONCE after the scheduler has had time to settle.
            if (
                not retried_run
                and clock() - started_at >= 2.0
                and clock() < deadline
                and info.last_task_result == 0x41306
                and info.last_run_time_ms is not None
                and before_info is not None
                and info.last_run_time_ms == before_info.last_run_time_ms
            ):
                retried_run = True
                try:
                    retry_started = run(*task_run_args(name))
                except (OSError, subprocess.SubprocessError):
                    retry_started = None
                if retry_started is not None and retry_started.returncode == 0:
                    sleep_fn(max(0.01, interval))
                    continue
            if (
                info.last_task_result is not None
                and not _is_scheduler_success_result(info.last_task_result)
                and info.state != 4
            ):
                run_advanced = info.last_run_time_ms is not None and (
                    before_info is None
                    or before_info.last_run_time_ms is None
                    or info.last_run_time_ms != before_info.last_run_time_ms
                )
                result_changed = (
                    before_info is not None
                    and info.last_task_result != before_info.last_task_result
                )
                if run_advanced or result_changed or saw_running or clock() >= deadline:
                    return TaskActionOutcome(
                        False,
                        _with_log_hint(
                            (
                                f"task {name} did not start a running daemon "
                                f"(LastTaskResult={_format_last_result(info.last_task_result)})"
                            ),
                            log_hint,
                        ),
                    )

        if clock() >= deadline:
            last_code = last_info.last_task_result if last_info is not None else None
            return TaskActionOutcome(
                False,
                _with_log_hint(
                    (
                        f"task {name} did not produce a running daemon within "
                        f"{max(0.0, timeout):.0f}s "
                        f"(LastTaskResult={_format_last_result(last_code)})"
                    ),
                    log_hint,
                ),
            )
        sleep_fn(max(0.01, interval))


def restart_task(
    name: str,
    *,
    identity: TaskDaemonIdentity,
    log_hint: str = "",
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    stop_timeout: float = TASK_STOP_TIMEOUT_S,
    start_timeout: float = TASK_START_TIMEOUT_S,
    interval: float = TASK_POLL_INTERVAL_S,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> TaskActionOutcome:
    """Verified schtasks restart: stop process tree + wait, then start fresh.

    Records the pre-stop daemon pids on Windows and passes them to
    :func:`start_task` as ``exclude_pids``, so a restart can ONLY report success
    on a daemon pid other than one that was already running beforehand.
    """
    pre_pids: tuple[int, ...] = ()
    if _on_windows():
        pre_procs = _query_windows_processes(identity, runner=runner or schtasks)
        if pre_procs is not None:
            pre_pids = tuple(sorted({p.pid for p in pre_procs if _matches_identity(p, identity)}))
    stopped = stop_task(
        name,
        identity=identity,
        log_hint=log_hint,
        runner=runner,
        timeout=stop_timeout,
        interval=interval,
        sleep=sleep,
        monotonic=monotonic,
    )
    if not stopped.ok:
        return stopped
    return start_task(
        name,
        identity=identity,
        log_hint=log_hint,
        exclude_pids=pre_pids,
        runner=runner,
        timeout=start_timeout,
        interval=interval,
        sleep=sleep,
        monotonic=monotonic,
    )


def _with_log_hint(message: str, log_hint: str) -> str:
    text = message if not log_hint or log_hint in message else f"{message}; see {log_hint}"
    return text[:400]


def windows_listening_pids(
    port: int,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> set[str] | None:
    """Pids listening on TCP ``port`` on Windows via ``Get-NetTCPConnection``.

    Uses PowerShell's ``-State Listen`` parameter binding (language-neutral,
    unlike ``netstat``'s localized state column which reads ``ABHOEREN`` on
    German Windows) and numeric ``LocalPort`` / ``OwningProcess`` properties
    emitted as JSON. Returns ``None`` on query failure -- never ``set()`` on an
    unreadable probe, which a caller would misread as "the port is free".
    """
    script = (
        "$OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        f"$rows = @(Get-NetTCPConnection -State Listen -ErrorAction Stop | "
        f"Where-Object {{ $_.LocalPort -eq {int(port)} }} | "
        "ForEach-Object { [PSCustomObject]@{ "
        "OwningProcess = [int]$_.OwningProcess } }); "
        "ConvertTo-Json -InputObject $rows -Compress"
    )
    result = _run_windows_command(
        [
            _powershell_exe(),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ],
        timeout=15.0,
        runner=runner,
    )
    if result.returncode != 0:
        return None
    body = (result.stdout or "").lstrip("\ufeff").strip()
    if not body:
        return set()
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if isinstance(data, dict):
        items: list[object] = [data]
    elif isinstance(data, list):
        items = data
    else:
        return None
    pids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return None
        raw_pid = item.get("OwningProcess")
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, (int, str)):
            return None
        try:
            pid = int(raw_pid)
        except ValueError:
            return None
        if pid > 0:
            pids.add(str(pid))
    return pids


def _is_daemon_worker(proc: WindowsProcess) -> bool:
    image = (proc.name or "").strip().replace("/", "\\").rsplit("\\", 1)[-1].casefold()
    return image != "cmd.exe"


def daemon_pids(
    identity: TaskDaemonIdentity,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[int, ...]:
    """Live daemon worker pids matching ``identity`` on Windows (sorted, unique)."""
    if not _on_windows():
        return ()
    procs = _query_windows_processes(identity, runner=runner)
    if procs is None:
        return ()
    return tuple(
        sorted({p.pid for p in procs if _matches_identity(p, identity) and _is_daemon_worker(p)})
    )


def task_port_from_record(record_path: Path | None, default: int) -> int:
    """Best-effort ``--port`` from our saved task XML copy, else ``default``.

    ``service_action`` takes no port argument, and a daemon installed on a custom
    port still needs its process identity matcher to name THAT port rather than
    the module default.
    """
    if record_path is None:
        return default
    try:
        text = Path(record_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return default
    match = re.search(r'--port(?:\s+|=)"?(\d+)', text)
    return int(match.group(1)) if match else default
