"""The OS-owned gesture for a device-admission write.

This module launches a command; it never accepts or resolves an admin password.
Onboarding keeps its existing printed/sudo routes. Admission uses this separate
entry point because a stored password is not proof that a person confirmed a
phone. Real UAC, polkit and SecurityAgent behaviour requires attended host QA.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass

from local_operator.operator import trust


@dataclass(frozen=True)
class ElevationResult:
    """The launcher's outcome, including the cancellation the caller must preserve.

    ``refusal`` is the SENTENCE explaining that no gesture could be asked for at all
    (UAC off or set never-notify, no polkit and no sudo). It is carried rather than
    printed here because this module only launches a command; the caller owns the
    stream it reports on — and it is carried at all because discarding it made every
    one of those states exit silently while the pairing card promised a prompt
    (design round 1, D2).

    ``diagnosis`` is the privileged command's OWN error output, on macOS only, for a
    run that failed without being cancelled. macOS captures osascript's stderr to read
    the cancel number, so the install script's refusal ("the installed anchor changed
    after it was read; nothing was installed") no longer reached the terminal and the
    user saw only the generic "did not complete" (agent review round 4, m3). It is
    carried for the same reason ``refusal`` is, and is empty on a cancel: a cancel
    already has its own sentence and osascript's "User canceled. (-128)" adds nothing.
    """

    exit_code: int
    cancelled: bool = False
    refusal: str = ""
    diagnosis: str = ""
    #: A machine code for a refusal a caller must branch on without parsing the
    #: sentence (today only :data:`REFUSAL_NO_PASSWORD_PROMPT`); ``""`` otherwise.
    refusal_code: str = ""


def _without_sudo(command: list[list[str]]) -> list[list[str]]:
    """Remove sudo: the OS launcher, not the inner command, supplies elevation."""
    return [argv[1:] if argv and argv[0] == "sudo" else argv for argv in command]


#: WHY the OS is asking (pairing design v2 §2.4, D1). Three fixed purposes, never free
#: text: the prompt is the agent-proof boundary, so its sentence must not be something a
#: caller can word. A revoke used to show "confirm a phone", which is the opposite of
#: what the person was doing. C3 (operator-authority setup) adds the third caller; this
#: signature (a keyword with the historical default) is the minimal one both share.
PURPOSE_CONFIRM = "confirm"
PURPOSE_REMOVE = "remove"
PURPOSE_SETUP = "setup"


_UAC_PRELUDE_TITLE_EN = "Local Operator — Administrator approval"
_UAC_PRELUDE_BODY_EN = (
    "Local Operator is about to use Windows administrator consent to update its "
    "operator security settings. In the Windows prompt that opens next, check "
    "Program: Windows PowerShell and Verified publisher: Microsoft Windows — that "
    "is Windows' built-in prompt Local Operator uses."
)


#: `MB_ICONSHIELD` (0x00000040) | `MB_OK` (0x00000000) for the pre-UAC prelude dialog.
_MB_ICONSHIELD_OK = 0x00000040


def _message_box_w(title: str, body: str, flags: int) -> None:
    """Thin seam around `user32.MessageBoxW` (monkeypatchable in tests).

    Uses `getattr` so pyright never needs a platform-specific ignore on `ctypes.windll`.
    """
    import ctypes

    windll = getattr(ctypes, "windll", None)
    user32 = getattr(windll, "user32", None) if windll is not None else None
    if user32 is None:
        raise RuntimeError("user32.MessageBoxW is unavailable on this host")
    user32.MessageBoxW(None, body, title, flags)


def _windows_uac_prelude() -> None:
    """Show a native shield-icon prelude dialog right BEFORE Windows UAC opens.

    Windows `run_elevated` elevates `powershell.exe` via `Start-Process -Verb RunAs`,
    so the UAC secure desktop names `Windows PowerShell` and its icon (which we do
    NOT fake). Naming that exact Program and `Microsoft Windows` publisher in our
    own dialog first lets the human recognise and verify the real Windows prompt.

    Best-effort ONLY: translation or ctypes/user32 failures (headless/service hosts)
    are swallowed so UAC always still launches.
    """
    title = _UAC_PRELUDE_TITLE_EN
    body = _UAC_PRELUDE_BODY_EN
    try:
        from local_operator.i18n.keys import operator_pairing as copy
        from local_operator.i18n.text import tr

        t = tr("operator.pairing")
        title = t(copy.prompt_uac_prelude_title())
        body = t(copy.prompt_uac_prelude_body())
    except Exception:
        pass
    try:
        _message_box_w(title, body, _MB_ICONSHIELD_OK)
    except Exception:
        pass


def _purpose_prompt(purpose: str) -> str | None:
    """The keyed dialog sentence for ``purpose`` (``operator.pairing.prompt.*``)."""
    from local_operator.i18n.keys import operator_pairing as copy
    from local_operator.i18n.text import tr

    message = {
        PURPOSE_CONFIRM: copy.prompt_confirm,
        PURPOSE_REMOVE: copy.prompt_remove,
        PURPOSE_SETUP: copy.prompt_setup,
    }.get(purpose)
    return tr("operator.pairing")(message()) if message is not None else None


def _macos_prompt(command: list[list[str]], purpose: str = PURPOSE_CONFIRM) -> list[str]:
    from local_operator.operator import format_install_commands

    prompt = _purpose_prompt(purpose)
    if prompt is None:
        raise ValueError(f"unknown elevation purpose: {purpose!r}")
    # The sentence sits inside an AppleScript string literal below; a translation is data,
    # so it gets the same escaping as the script rather than trusting the catalogue.
    prompt = prompt.replace("\\", "\\\\").replace('"', '\\"')

    script = format_install_commands(_without_sudo(command))
    # The script is a shell-quoted argv, then an AppleScript string literal. Both
    # quoting layers are required; interpolating either one alone is an injection.
    quoted = script.replace("\\", "\\\\").replace('"', '\\"')
    return [
        "osascript",
        "-e",
        f'do shell script "{quoted}" with administrator privileges with prompt "{prompt}"',
    ]


def windows_uac_refusal() -> str | None:
    """Why UAC cannot ask for a gesture here, as the sentence a person reads, or ``None``.

    ONE REMEDY PER BRANCH (design round 2, D11). An unreadable policy is not proof that
    UAC is off — it may well be on — so telling that person to "turn it back on" sent
    them to fix something that was not broken. Each branch now says what it knows.
    """
    unreadable = (
        "Windows did not say whether it will ask you for approval, so no phone was "
        "confirmed. Check that User Account Control is on, then try again."
    )
    # A STATIC platform check, not only the ImportError below: pyright narrows on
    # ``sys.platform`` and so type-checks the registry calls against the real
    # ``winreg`` stubs instead of reporting them unknown off Windows. Off Windows the
    # answer is the same as an unreadable policy -- nothing proves UAC will ask.
    if sys.platform != "win32":
        return unreadable
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System",
        ) as key:
            enabled = winreg.QueryValueEx(key, "EnableLUA")[0]
            consent = winreg.QueryValueEx(key, "ConsentPromptBehaviorAdmin")[0]
    except (ImportError, OSError):
        # A missing/unreadable policy must not become a claim that UAC will ask.
        return unreadable
    if not enabled or consent == 0:
        return (
            "Windows User Account Control is set not to ask for approval, so this "
            "computer cannot confirm a phone. Nothing was confirmed. Turn User Account "
            "Control back on and try again."
        )
    return None


#: The sentence for a host with no launcher that can ask a person (design round 2,
#: D11): it names a next step, and not "polkit", a word a phone owner never met.
NO_LAUNCHER_REFUSAL = (
    "This computer has no way to ask you for an administrator's approval, so nothing "
    "was confirmed. Install sudo (or ask whoever runs this computer to), then try again."
)


def prompt_refusal(*, windows: bool | None = None) -> str | None:
    """Why no in-person prompt CAN appear on this host, or ``None`` when one can.

    SPLIT OUT OF ``run_elevated`` SO A CALLER CAN ASK BEFORE IT PROMISES (design round
    2, D8). The CLI prints the gesture it is about to ask for ("Your Mac will ask for
    your admin password."); printed before this question was answered, that promise
    sat one line above the sentence admitting no prompt could happen. Both the caller's
    pre-check and ``run_elevated`` read this one function, so they cannot disagree.
    """
    is_windows = trust._on_windows() if windows is None else windows
    if is_windows:
        return windows_uac_refusal()
    if sys.platform == "darwin":
        return None
    if pkexec_path() is not None or shutil.which("sudo") is not None:
        return None
    return NO_LAUNCHER_REFUSAL


#: Where pkexec is trusted to live (agent review R1-5). It is resolved from these
#: FIXED system paths, never from ``PATH``: ``PATH`` usually starts with a
#: user-writable directory (``~/.local/bin``), so a same-user process could plant a
#: ``pkexec`` there that passes the "a GUI prompt can appear" gate and then runs
#: ``sudo -n`` with no human on a passwordless host. A pkexec that exists only in a
#: user directory therefore counts as no pkexec at all.
_TRUSTED_PKEXEC_PATHS: tuple[str, ...] = ("/usr/bin/pkexec", "/bin/pkexec")

#: TEST-LAUNCHER-ONLY SEAM, the same shape as ``trust._ANCHOR_ROOT_OVERRIDE``:
#: assigned nowhere under ``local_operator/`` and reachable from no env var, config
#: key or request — only a test (``tests/conftest.py`` pins it to a path that does
#: not exist, so no unit test can reach a real pkexec) or an in-process QA/visual
#: launcher sets it, to a shim it owns. ``None`` means the trusted paths above.
#: Since R1-5 a ``PATH`` shim no longer shadows pkexec; this is the replacement.
_PKEXEC_CANDIDATES_OVERRIDE: tuple[str, ...] | None = None


def pkexec_path() -> str | None:
    """The absolute pkexec to launch, from the trusted set only, or ``None``."""
    candidates = (
        _TRUSTED_PKEXEC_PATHS
        if _PKEXEC_CANDIDATES_OVERRIDE is None
        else _PKEXEC_CANDIDATES_OVERRIDE
    )
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


#: osascript's error number for "User canceled." on an administrator-privileges
#: prompt. osascript exits 1 for EVERY script error — including the install script
#: refusing because the anchor changed (its `exit 3`) — so the exit code alone cannot
#: tell a cancel from a failure (agent review round 3, m2); this number can.
_OSASCRIPT_USER_CANCELED = "(-128)"


#: The machine code a ``run_elevated(..., terminal_sudo=False)`` refusal carries in
#: ``ElevationResult.refusal_code`` when Linux has no pkexec (design v2 §6 item 2).
REFUSAL_NO_PASSWORD_PROMPT = "no_password_prompt"


def no_password_prompt_refusal() -> str:
    """The U18 sentence: this host can show no GUI password prompt (A2, U18)."""
    from local_operator.i18n.keys import wire_operator_setup as _ws
    from local_operator.i18n.text import tr

    return tr("wire.operator_setup")(_ws.refused_no_password_prompt())


def gui_prompt_refusal(*, windows: bool | None = None) -> str | None:
    """Like :func:`prompt_refusal`, but a terminal ``sudo`` does not count.

    FOR CALLERS WITH NO TERMINAL A PERSON IS LOOKING AT — the desktop server (design
    v2 §6 item 2). ``prompt_refusal`` accepts a bare ``sudo`` because a TTY-owning
    caller (the CLI, the TUI under ``App.suspend()``) gets a real in-person password
    prompt from it. A server has no TTY, so ``sudo`` there either fails or — under
    passwordless sudo — SUCCEEDS WITH NO HUMAN AT ALL, which would turn "an OS prompt
    a person must answer" into "any bearer holder installs authority". So on Linux
    only pkexec (a polkit dialog) counts here; macOS and Windows have their own GUI
    prompts and answer exactly as :func:`prompt_refusal` does.
    """
    is_windows = trust._on_windows() if windows is None else windows
    refusal = prompt_refusal(windows=is_windows)
    if refusal is not None:
        return refusal
    if is_windows or sys.platform == "darwin":
        return None
    if pkexec_path() is None:
        return no_password_prompt_refusal()
    return None


def run_elevated(
    command: list[list[str]],
    *,
    windows: bool | None = None,
    purpose: str = PURPOSE_CONFIRM,
    terminal_sudo: bool = True,
) -> ElevationResult:
    """Launch the platform's in-person admin gesture, without a shell wrapper.

    ``purpose`` picks one of the fixed prompt sentences (macOS shows it in the dialog);
    other platforms' launchers have no prompt text to set.

    ``terminal_sudo=False`` REFUSES the headless ``sh -c sudo`` fallback instead of
    running it, for callers with no terminal (the desktop server, design v2 §6
    item 2). It is enforced HERE, where the launcher is chosen, not only by the
    caller's precheck, so the pkexec answer that was checked is the one acted on.
    """
    is_windows = trust._on_windows() if windows is None else windows
    refusal = prompt_refusal(windows=is_windows)
    if refusal is not None:
        # The honest account of why no prompt can appear travels to the caller
        # instead of the bare exit code that used to say nothing at all (design
        # round 1, D2).
        return ElevationResult(2, refusal=refusal)
    # Checked on EVERY platform, not only where macOS renders the sentence: an unknown
    # purpose is a programming error, and a Linux/Windows host must not quietly accept a
    # caller that the Mac would refuse.
    if _purpose_prompt(purpose) is None:
        raise ValueError(f"unknown elevation purpose: {purpose!r}")
    # A flag rather than ``argv[0] == "pkexec"``: argv[0] is now an absolute path.
    via_pkexec = False
    if is_windows:
        # install_commands' Windows command is ShellExecute runas via PowerShell;
        # running it here (unlike onboarding) raises UAC and waits for its result.
        argv = command[0]
    elif sys.platform == "darwin":
        argv = _macos_prompt(command, purpose)
    elif (pkexec := pkexec_path()) is not None:
        from local_operator.operator import format_install_commands, polkit_branding

        branded = polkit_branding.pkexec_install_argv(pkexec, command)
        if branded is not None:
            argv = branded
        else:
            # The ABSOLUTE trusted path, so the binary checked is the binary run (R1-5).
            argv = [pkexec, "sh", "-c", format_install_commands(_without_sudo(command))]
        via_pkexec = True
    elif not terminal_sudo:
        return ElevationResult(
            2, refusal=no_password_prompt_refusal(), refusal_code=REFUSAL_NO_PASSWORD_PROMPT
        )
    else:
        # Headless Linux has no polkit agent. sudo's terminal prompt is still an
        # in-person gesture; its password never passes through this process.
        argv = ["sh", "-c", " && ".join(shlex.join(row) for row in command)]
    darwin = sys.platform == "darwin" and not is_windows
    try:
        if is_windows:
            # Runs strictly on Windows, immediately before UAC's subprocess starts.
            _windows_uac_prelude()
        # Only osascript's stderr is captured: it carries the cancel number and no
        # secret, while sudo/pkexec keep the terminal they prompt on. ``text=True``
        # everywhere so the captured stream is always ``str`` (with nothing captured
        # it changes nothing).
        result = subprocess.run(argv, check=False, capture_output=darwin, text=True)
    except OSError:
        return ElevationResult(1)
    cancelled = (
        (darwin and result.returncode == 1 and _OSASCRIPT_USER_CANCELED in (result.stderr or ""))
        or (via_pkexec and result.returncode in (126, 127))
        or (argv[0] == "sh" and result.returncode in (1, 130, -2))
        or (is_windows and result.returncode in (1223, -1073740771))
    )
    diagnosis = ""
    if darwin and result.returncode != 0 and not cancelled:
        # Bounded: it is printed to a terminal, and a runaway script must not flood it.
        diagnosis = (result.stderr or "").strip()[:2000]
    return ElevationResult(result.returncode, cancelled, diagnosis=diagnosis)


def confirm_card_copy(
    *, windows: bool | None = None, purpose: str = PURPOSE_CONFIRM
) -> tuple[str, str, str]:
    """The confirming card's words: title, body, and the gesture it promises.

    ONE source for the fleet promise, because two copies of it drift exactly where a
    person cannot check them (decision 9).

    IT HAS TWO CONSUMERS, and each takes the part it owns. The desktop card renders
    title+body from the mesh lane's contract. The CLI takes the GESTURE sentence and
    prints it before it asks, so the promise printed on the verb and the prompt that
    follows cannot disagree — and when no prompt can be asked for at all, the same
    run prints why (``handlers._admission_install``); agent review round 2, m6.

    ``windows`` defaults to the host, matching :func:`run_elevated`, so a caller
    cannot promise the wrong platform's gesture by forgetting to pass it.

    ``purpose`` is the SAME closed set the OS prompt uses (design v2 §2.4), so the
    card a person reads and the dialog that follows name the same action. Confirm keeps
    its card exactly as it was; turning on approvals (:data:`PURPOSE_SETUP`) gets the
    setup offer's own title and sentence. The removal body is left to the revoke
    surface that owns it (C2), so it returns only a title and the neutral ``""``.
    The gesture sentence is the same for every purpose: it names the OS step, not
    the action.
    """
    is_windows = trust._on_windows() if windows is None else windows
    if purpose == PURPOSE_SETUP:
        from local_operator.i18n.keys import wire_operator_setup as _ws
        from local_operator.i18n.text import tr

        _s = tr("wire.operator_setup")
        title, body = _s(_ws.title_phone_approvals()), _s(_ws.body_phone_approvals())
    elif purpose == PURPOSE_REMOVE:
        from local_operator.i18n.keys import wire_operator_setup as _ws
        from local_operator.i18n.text import tr

        title, body = tr("wire.operator_setup")(_ws.title_remove_phone()), ""
    elif purpose == PURPOSE_CONFIRM:
        title = "Confirm this phone on this computer"
        body = (
            "Confirming lets this phone approve things on this computer. It will also be "
            "trusted on any computer that joins this one later. Computers that joined "
            "earlier keep their own list."
        )
    else:
        # The silent fallback to the confirm card is exactly the mislabelled prompt the
        # purpose set exists to prevent.
        raise ValueError(f"unknown elevation purpose: {purpose!r}")
    # D13 (design v2 A2): name the Touch ID step and say whose password it is, so a person
    # who signed in with Radient does not type their Radient password into the OS prompt.
    from local_operator.i18n.keys import operator_pairing as copy
    from local_operator.i18n.text import tr

    _t = tr("operator.pairing")
    if is_windows:
        gesture = _t(copy.gesture_windows())
    elif sys.platform == "darwin":
        gesture = _t(copy.gesture_mac())
    else:
        gesture = _t(copy.gesture_other())
    return title, body, gesture


__all__ = [
    "NO_LAUNCHER_REFUSAL",
    "PURPOSE_CONFIRM",
    "PURPOSE_REMOVE",
    "PURPOSE_SETUP",
    "REFUSAL_NO_PASSWORD_PROMPT",
    "ElevationResult",
    "confirm_card_copy",
    "gui_prompt_refusal",
    "no_password_prompt_refusal",
    "pkexec_path",
    "prompt_refusal",
    "run_elevated",
    "windows_uac_refusal",
]
