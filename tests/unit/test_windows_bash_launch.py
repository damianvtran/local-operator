r"""A Windows shell runs the script it was given, character for character.

Every runtime splits a command line by its own rules (Git's bash turned ``\\``
into ``\`` and globbed a script with no blank in it), so the line carries only a
constant and the script travels in the environment. The native half asks the
shells on the Windows runner; stdin, which nothing re-parses, is the reference.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from local_operator import procstate
from local_operator.harness import verifier_tools
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.tools import builtin, shell_env

GIT = Path(r"C:\Program Files\Git")
BOOTSTRAP = builtin._BASH_BOOTSTRAP
NAME = builtin.BASH_SCRIPT_ENV
START = {builtin.BASH_START_ENV: builtin._BASH_START}
#: The longest script one environment entry holds.
ROOM = 32_767 - len(NAME + "=") - 1

Launch = tuple[list[str], dict[str, str]]
Launcher = Callable[[str, str], Launch]

native = pytest.mark.skipif(sys.platform != "win32", reason="needs a Windows shell")


def _payloads() -> list[str]:
    """Text a heredoc must carry unchanged: every backslash run before every neighbour."""
    runs = ["a" + "\\" * n for n in range(6)]
    after = ["x", " x", "$HOME", "'", '"', "`", "\n", "*", "é", "日本", ""]
    return [run + tail + ("b" if tail else "") for run in runs for tail in after] + [
        r"C:\Users\me",
        r"\\server\share\x",
        r"\\?\C:\x",
        r'say "a\\" b\\\"',
        r"^\s*\d+\\.(\w+)$",
        "tab\there\\\\",
        '"',
        '""\\"',
        "'\\''",
        "~ {a,b} [ab]* ?",
        "%PATH% ^& !x!",
    ]


#: ``{}`` is a payload. The first starts with a comment holding it, too.
HEREDOCS = ("# {}\ncat <<'EOF'\n{}\nEOF\n", "cat <<'EOF'\n{}\nEOF")

SCRIPTS = [
    *(form.replace("{}", text) for form in HEREDOCS for text in _payloads()),
    r"printf '%s\n' 'a\\b' " + '"q\\"r" "c\\\\d"',
    r"printf 'a\tb\\n\n'",
    r"echo 'x' | sed 's/x/\\/g'",
    r"echo 'a/b' | sed 's/\//\\\\/g'",
    r"echo 'a.b' | grep -E '^a\.b$'",
    r"printf '%s' '\\srv\share\x'",
    "echo a \\\n b",
    "echo a\\\\",
    "echo a\\",
    'x=\'a\\\\b\'\necho "$x"\necho "${x//\\\\/_}"',
    "x='a\\\\b';echo\t$x",
    "for f in 'a\\\\b' c; do\n\techo \"$f\"\ndone",
    'echo "a\\\\\\$(echo RAN)"',
    "echo 'né 日本 \\\\'",
    # No blank anywhere: these used to arrive unquoted.
    *(
        "echo${IFS}" + text
        for text in (
            r"a\b",
            r"a\\b",
            r"a\\\b",
            r"C:\\Users\\me",
            r"\\\\srv\\share",
            "'C:\\x'",
            '"C:\\x"',
            '"a\\\\"',
            "'*'",
            "*",
            "?",
            "~",
            "{a,b}",
            '"$HOME"',
            "é\\\\é",
            "a\\",
        )
    ),
    "echo\n",
    "(echo)",
    # Cygwin reads text starting with a drive or a UNC path by other rules.
    *(
        start + r""" '\.py$' "a\\b" || printf '%s\n' '\.py$' 'a\\b' "c\\\\d" \\e"""
        for start in ("C:/nope/x.exe", r"C:\\nope\\x.exe", '"C:/nope/x.exe"', r"\\srv\share\x")
    ),
    # Doubling or halving these runs a second command: the review's cases, made harmless.
    r"C:/nope/x.exe \;echo RAN",
    r"echo \;echo RAN",
    r"echo \\\;echo RAN",
    r"find . -maxdepth 0 -exec echo {} \;",
]

#: How a script ends, and what it can see. A plain ``-c`` delivers these intact,
#: so it is the reference; ``$0`` and ``$?`` would differ over stdin.
BEHAVIOURS = [
    "exit 3",
    "echo a; exit",
    "(exit 7) ",
    "false; echo $?",
    "echo $? $# $0",
    "echo $- ${s-unset}",
    "set -e; false; echo no",
    "set -e\nfalse | true\necho a\nfalse\necho no",
    "set -u; echo $nope; echo no",
    "trap 'echo bye' EXIT; exit 4",
    ERR_AT_END := "trap 'echo err' ERR; false; echo a; false && true",
    "echo $LINENO\necho $LINENO",
    "nope --x; echo $?",
    "cat <<EOF\n$(echo a) b\nEOF",
    "cat <<EOF\na b",
    "read x; echo got $x",
    "exec echo a b",
    "f() { return 8; }; f",
    "# only a comment",
    "",
    "  ",
    "\n \n",
]
SYNTAX_ERRORS = ["if true", "echo a\nif true", "echo )", "echo a\necho )", "echo 'a b", "; echo a"]
#: The script is in no child's environment, nor in the shell's own variables.
UNSEEN = "env | grep -c LOP_BASH; set | grep -c ^LOP_BASH; echo end"


def _run(launch: Launch, cwd: Path, stdin: str = "") -> tuple[int, bytes]:
    argv, extra = launch
    ran = subprocess.run(
        argv,
        input=stdin.encode("utf-8", "surrogatepass"),
        cwd=cwd,
        env={**os.environ, **extra},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    return ran.returncode, ran.stdout


def _run_all(launches: list[Launch], cwd: Path, stdin: list[str]) -> list[tuple[int, bytes]]:
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda launch, text: _run(launch, cwd, text), launches, stdin))


@pytest.fixture
def windows_launch(monkeypatch: pytest.MonkeyPatch) -> Launcher:
    """``bash_launch`` as on Windows, on any host, for the tools as well."""
    real = builtin.bash_launch

    def launch(shell: str, command: str) -> Launch:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(procstate, "_PLATFORM", "win32")
            return real(shell, command)

    monkeypatch.setattr(builtin, "bash_launch", launch)
    return launch


def test_posix_is_a_plain_dash_c(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(procstate, "_PLATFORM", "linux")
    for script in [*SCRIPTS, *BEHAVIOURS, "x" * 100_000]:
        assert builtin.bash_launch("/bin/bash", script) == (["/bin/bash", "-c", script], {})


@pytest.mark.parametrize(
    "name", ["bash.exe", "BASH.EXE", "sh.exe", "zsh", "bash5.exe", "mybash.cmd", "busybox.exe"]
)
def test_windows_puts_only_a_constant_on_the_command_line(
    name: str, windows_launch: Launcher
) -> None:
    shell = "C:\\Git\\bin\\" + name
    for script in SCRIPTS:
        launch = [shell, "-c", BOOTSTRAP], {**START, NAME: script}
        assert windows_launch(shell, script) == launch
    # Quoted everywhere, with nothing inside that a runtime or cmd.exe acts on.
    assert " " in BOOTSTRAP and not set(BOOTSTRAP) & set("\"'\\*[]~&|<>^%!()\n")
    # This one goes through an unquoted expansion: no globs, no blanks to lose.
    start = builtin._BASH_START
    assert start == " ".join(start.split()) and not set(start) & set("*?[\\")


@pytest.mark.parametrize("name", ["pwsh.exe", "PowerShell.exe", "pwsh-preview.cmd", "cmd.exe"])
def test_a_shell_that_is_not_sh_gets_its_command_as_is(name: str, windows_launch: Launcher) -> None:
    shell = "C:\\x\\" + name
    assert windows_launch(shell, "echo\\\\") == ([shell, "-c", "echo\\\\"], {})


def test_too_long_says_so_and_what_to_do(windows_launch: Launcher) -> None:
    assert windows_launch("bash.exe", "x" * ROOM)[1][NAME] == "x" * ROOM
    for shell, script in (
        ("bash.exe", "x" * (ROOM + 1)),
        ("bash.exe", "\U0001f600" * (ROOM // 2 + 1)),  # two units each on Windows
        ("pwsh.exe", "x" * 32_767),
    ):
        with pytest.raises(builtin.CommandTooLongError, match="too long .*\n.*in a file"):
            windows_launch(shell, script)


@pytest.mark.skipif(sys.platform == "win32", reason="the native cases cover Windows")
@pytest.mark.parametrize("name", ["bash", "sh"])
def test_the_bootstrap_behaves_like_a_plain_dash_c(
    name: str, windows_launch: Launcher, tmp_path: Path
) -> None:
    shell = shutil.which(name) or ""
    if not shell:
        pytest.skip(f"no {name}")
    (tmp_path / "a").touch()
    scripts = [*SCRIPTS[2 * len(_payloads()) :], *BEHAVIOURS, *SYNTAX_ERRORS]
    stdin = ["in\n"] * len(scripts)
    wants = _run_all([([shell, "-c", script], {}) for script in scripts], tmp_path, stdin)
    found = _run_all([windows_launch(shell, script) for script in scripts], tmp_path, stdin)
    for script, want, got in zip(scripts, wants, found, strict=True):
        if script in SYNTAX_ERRORS:  # bash 3.2 exits 1 here, not 2
            want, got = (bool(want[0]), want[1]), (bool(got[0]), got[1])
        assert got == want, script
    assert _run(windows_launch(shell, UNSEEN), tmp_path) == (0, b"0\n0\nend\n")


def test_a_shell_the_script_did_not_reach_fails(tmp_path: Path) -> None:
    shell = builtin.resolve_bash_shell(None)
    assert NAME not in os.environ
    for text, env in (
        (BOOTSTRAP, {}),
        (BOOTSTRAP, START),
        # As through the old WSL launcher, which evaluates the text once more.
        (f'bash -c "{BOOTSTRAP}"', {}),
    ):
        assert _run(([shell, "-c", text], env), tmp_path)[0]


def test_the_tools_run_what_they_were_given(
    windows_launch: Launcher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real ``bash`` tool and verifier, under the strictest policy."""
    strict = shell_env.ShellEnvironmentPolicy(
        mode=shell_env.MODE_ALLOWLIST, exclude=frozenset({NAME, *START})
    )
    monkeypatch.setattr(builtin, "_bash_env_policy", lambda *_: strict)
    tool = builtin.build_bash_tool()
    inspector = verifier_tools.build_local_verifier_inspector(cwd=tmp_path)
    context = ToolContext(cwd=str(tmp_path), session_id="launch-test")

    async def go() -> None:
        body = "\n".join(_payloads())
        ran = await tool.execute(
            "t1", {"command": f"cat > out.txt <<'EOF'\n{body}\nEOF"}, None, None, context
        )
        assert not ran.is_error, ran.text
        assert (tmp_path / "out.txt").read_bytes().decode() == body + "\n"
        for command, printed in (
            (r"echo 'a\\b' '\\srv\x'", r"a\\b \\srv\x"),
            ("echo\t'*'\\\\", "*\\"),
            ("echo seen=$(env | grep -c LOP_BASH)", "seen=0"),
        ):
            for run in (tool, inspector):
                found = await run.execute("t2", {"command": command}, None, None, context)
                assert not found.is_error and printed in found.text, (command, found.text)
        done: asyncio.Queue[str] = asyncio.Queue()
        jobs = AsyncJobManager(on_job_complete=lambda _id, text, _job: done.put_nowait(text))
        background = ToolContext(cwd=str(tmp_path), session_id="launch-test", jobs=jobs)
        call = {"command": r"echo 'bg\\b' 'c'", "background": True}
        started = await tool.execute("t4", call, None, None, background)
        assert not started.is_error, started.text
        assert r"bg\\b c" in await asyncio.wait_for(done.get(), 60)
        # What the user reads names neither variable.
        failed = await tool.execute("t3", {"command": "echo hi; exit 3"}, None, None, context)
        assert "hi" in failed.text and "LOP_BASH" not in failed.model_dump_json()

    asyncio.run(go())


def test_the_bash_tool_reports_a_command_too_long_to_start(
    windows_launch: Launcher, tmp_path: Path
) -> None:
    script = f"touch ran; echo '{'x' * ROOM}'"
    context = ToolContext(cwd=str(tmp_path), session_id="launch-test")

    async def go() -> ToolResult:
        tool = builtin.build_bash_tool()
        return await tool.execute("t1", {"command": script}, None, None, context)

    ran = asyncio.run(go())
    assert ran.is_error and "too long for Windows to start" in ran.text and "file" in ran.text
    assert not (tmp_path / "ran").exists()


def test_the_verifier_never_picks_the_old_wsl_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("PATH", "")
    for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(root, raising=False)
    wsl = r"C:\Windows\System32\bash.exe"
    monkeypatch.setattr(shutil, "which", lambda *_, **__: wsl)
    assert builtin.resolve_bash_shell(None) == wsl
    assert verifier_tools._resolve_inspect_shell() is None


@native
@pytest.mark.parametrize(
    "shell",
    [
        GIT / r"bin\bash.exe",
        GIT / r"usr\bin\bash.exe",
        "noglob",
        "wrapper.cmd",
        Path(r"C:\msys64\usr\bin\bash.exe"),
        Path(r"C:\cygwin64\bin\bash.exe"),
        "busybox",
    ],
    ids=["git-bin", "git-usr-bin", "git-noglob", "cmd-wrapper", "msys2", "cygwin", "busybox"],
)
def test_the_real_shell_runs_what_it_was_given(
    shell: str | Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prefix, program = [], str(shell)
    options: dict[str, str] = {}
    if shell == "noglob":  # the runtime then ends an argument at any inner quote
        program, options = str(GIT / r"bin\bash.exe"), {"MSYS": "noglob"}
    elif shell == "wrapper.cmd":
        program = str(tmp_path / "mybash.cmd")
        Path(program).write_text(f'@"{GIT}\\bin\\bash.exe" %*\n')
    elif shell == "busybox":
        program, prefix = shutil.which("busybox") or "", ["sh"]
    if not os.path.isfile(program):
        pytest.skip("not on this machine")
    cwd = tmp_path / "work"
    cwd.mkdir()
    (cwd / "a").touch()

    def plain(script: str) -> Launch:
        return [program, *prefix, "-c", script], options

    def launch(script: str) -> Launch:
        argv, extra = builtin.bash_launch(program, script)
        return [program, *prefix, *argv[1:]], {**options, **extra}

    launched = [launch(script) for script in SCRIPTS]
    none = [""] * len(SCRIPTS)
    wants = _run_all([([program, *prefix, "-s"], options)] * len(SCRIPTS), cwd, SCRIPTS)
    found = _run_all(launched, cwd, none)
    rows = list(zip(SCRIPTS, wants, found, strict=True))
    before = "-"
    if shell != "wrapper.cmd":  # there cmd.exe would act on the script itself
        plains = _run_all([plain(script) for script in SCRIPTS], cwd, none)
        before = str(sum(want != got for want, got in zip(wants, plains, strict=True)))

    endings = [*BEHAVIOURS, *SYNTAX_ERRORS]
    if shell == "busybox":  # its ERR trap fires once more, for the ``eval``
        endings.remove(ERR_AT_END)
    direct = [plain(script) for script in endings]
    if shell == "wrapper.cmd":
        direct = [([str(GIT / r"bin\bash.exe"), "-c", script], {}) for script in endings]
    stdin = ["in\n"] * len(endings)
    wants = _run_all(direct, cwd, stdin)
    found = _run_all([launch(script) for script in endings], cwd, stdin)
    rows += zip(endings, wants, found, strict=True)
    wrong = [row for row in rows if row[1] != row[2]]

    longest = "printf %s '" + "x" * (ROOM - 20) + "' | wc -c"
    for script, printed in (
        (UNSEEN, b"0\n0\nend"),
        (longest + " " * (ROOM - len(longest)), str(ROOM - 20).encode()),
    ):
        code, out = _run(launch(script), cwd)
        if (code, out.replace(b"\r", b"").strip()) != (0, printed):
            wrong.append((script[:60], (0, printed), (code, out)))
    with capsys.disabled():
        print(
            f"\nLAUNCH {program} {options or ''}: "
            f"{len(SCRIPTS)} scripts, {before} wrong as plain -c; "
            f"{len(endings)} behaviours; {len(wrong)} wrong now"
        )
    assert not wrong
    assert before != "0" or GIT not in Path(program).parents  # else this proves nothing


@native
def test_a_private_use_character_is_not_turned_into_syntax(tmp_path: Path) -> None:
    """MSYS maps U+F07C to ``|`` in file names; in a script it would be a pipe."""
    script = "echo a \uf07c echo b"
    shell = str(GIT / r"bin\bash.exe")
    assert _run(builtin.bash_launch(shell, script), tmp_path) == (0, f"{script[5:]}\n".encode())
