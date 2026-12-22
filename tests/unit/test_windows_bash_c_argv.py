r"""Git for Windows' bash runs the script it was given, character for character.

Its runtime re-parses the command line by rules ``subprocess`` does not quote
for: ``\\`` became ``\``, and a script with no blank in it also lost its quotes
and had its globs expanded. The native half asks the real ``bash.exe``; stdin,
which nothing re-parses, is the reference.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator import procstate
from local_operator.harness import verifier_tools
from local_operator.harness.types import ToolContext
from local_operator.tools import builtin

GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"

native = pytest.mark.skipif(sys.platform != "win32", reason="needs Git for Windows' bash")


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
]


def _received(argument: str) -> str:
    """What MSYS makes of the argument :mod:`subprocess` quotes, as measured natively."""
    line = subprocess.list2cmdline([argument])
    assert line.startswith('"') and line.endswith('"'), "an unquoted argument is globbed"
    out, i = [], 1
    while i < len(line) - 1:
        i += line[i] == "\\" and line[i + 1] in '\\"'
        out.append(line[i])
        i += 1
    return "".join(out)


@pytest.mark.parametrize("name", ["bash.exe", "BASH.EXE", "sh.exe", "zsh"])
def test_every_script_survives_the_command_line(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    for script in SCRIPTS:
        shell, flag, argument = builtin.bash_c_argv("C:\\Git\\bin\\" + name, script)
        assert (shell, flag) == ("C:\\Git\\bin\\" + name, "-c")
        blank = "" if " " in script or "\t" in script else " "
        assert _received(argument) == blank + script


def test_nothing_changes_where_the_runtime_is_not_msys(monkeypatch: pytest.MonkeyPatch) -> None:
    script = "echo\\\\"
    monkeypatch.setattr(procstate, "_PLATFORM", "linux")
    assert builtin.bash_c_argv("/bin/bash", script)[2] is script
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    for shell in (r"C:\Windows\System32\bash.exe", r"C:\Program Files\PowerShell\7\pwsh.exe"):
        assert builtin.bash_c_argv(shell, script) == [shell, "-c", script]


def _run(argv: list[str], cwd: Path, script: str | None = None) -> tuple[int, bytes, bytes]:
    ran = subprocess.run(
        argv, input=script and script.encode(), cwd=cwd, capture_output=True, timeout=60
    )
    return ran.returncode, ran.stdout, ran.stderr


@native
@pytest.mark.parametrize("tail", [r"bin\bash.exe", r"usr\bin\bash.exe"])
def test_the_real_bash_runs_what_it_was_given(tail: str, tmp_path: Path) -> None:
    shell = str(Path(GIT_BASH).parents[1] / tail)
    (tmp_path / "a").touch()
    wrong, wrong_before = [], 0
    for script in SCRIPTS:
        want = _run([shell, "-s"], tmp_path, script)[:2]
        got = _run(builtin.bash_c_argv(shell, script), tmp_path)
        if got[:2] != want:
            wrong.append((script, want, got))
        wrong_before += _run([shell, "-c", script], tmp_path)[:2] != want
    print(f"ARGV {tail}: {len(SCRIPTS)} scripts, {wrong_before} wrong as is, {len(wrong)} now")
    assert not wrong
    assert wrong_before  # else this test proves nothing


@native
def test_the_bash_tool_and_the_verifier_run_what_they_were_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = builtin.resolve_bash_shell(None)
    monkeypatch.setattr(verifier_tools, "_resolve_inspect_shell", lambda: shell)
    tool = builtin.build_bash_tool()
    inspector = verifier_tools.build_local_verifier_inspector(cwd=tmp_path)
    context = ToolContext(cwd=str(tmp_path), session_id="argv-test")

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
        ):
            for run in (tool, inspector):
                found = await run.execute("t2", {"command": command}, None, None, context)
                assert not found.is_error and printed in found.text, (command, found.text)

    asyncio.run(go())
