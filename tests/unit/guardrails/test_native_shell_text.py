"""``cmd`` and PowerShell text ranks as the bash with the same effect, on every host."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from local_operator.guardrails import classify, native_shell
from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call
from tests.unit.guardrails.windows_host import NATIVE_SCRIPTS

ME, OTHER = "aaaaaaaaaaaa", "bbbbbbbbbbbb"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    real = Path(os.path.realpath(tmp_path)) / "home"
    for folder in (f".local-operator/sessions/{OTHER}", "work/proj/build"):
        (real / folder).mkdir(parents=True)
    (real / ".local-operator/config.yml").write_text("x")
    (real / "work/proj/a.txt").write_text("x")
    monkeypatch.setenv("HOME", str(real))
    monkeypatch.setenv("USERPROFILE", str(real))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(real / ".local-operator"))
    return real.as_posix()


def _rank(command: str, home: str) -> str:
    env = {"HOME": home, "USERPROFILE": home, "LOCAL_OPERATOR_CONFIG_DIR": home + STATE}
    return classify.classify_bash(
        command.replace("{S}", home + STATE).replace("{H}", home),
        cwd=home + "/work/proj",
        env=env,
        scratchpad=f"{home}{STATE}/sessions/{ME}/scratchpad",
        session_id=ME,
    ).risk.name


STATE = "/.local-operator"
PROTECTED = [
    'cmd /c "rd /s /q {S}"',
    "cmd //c rd //s //q {S}",
    "cmd /c 'rd /s /q \"{S}\"'",
    'CMD.EXE /d /s /c "del /f /q {S}/config.yml"',
    'cmd /k "cd /d {H} && rmdir /s /q .local-operator"',
    'cmd /c "cd {H}&rd/s/q .local-operator"',
    'cmd /c "if exist {S} (rd /s/q {S}) else echo no"',
    'cmd /c "del /q {H}\\*.*"',
    'cmd /c "del /q {H}/*-operator"',
    'cmd /c "echo x>{S}/config.yml 2>&1"',
    'cmd /c "move {S}/config.yml b.txt"',
    "powershell -Command \"Remove-Item -Recurse -Force '{S}'\"",
    "powershell.exe -NoProfile -ExecutionPolicy Bypass -c 'ri -r -fo {S}/sessions/" + OTHER + "'",
    "powershell \"if (Test-Path '{S}') {{ Remove-Item '{S}' -Recurse }}\"".replace("{{", "{"),
    "pwsh -c 'rm -Recurse ~/.local-operator'",
    "pwsh -c 'Remove-Item -ErrorAction Ignore -LiteralPath:{S} -Recurse'",
    "pwsh -c 'Remove-Item build, {S} -Recurse'",
    "pwsh -c '$null = Remove-Item FileSystem::{S} -Recurse'",
    "pwsh -c 'cd {H}; erase .local-operator -r'",
    "pwsh -wd {H} -c 'rm -r .local-operator'",
    "pwsh -c '# don'\"'\"'t\nRemove-Item -Recurse {S}'",
    "pwsh -c 'Remove-Item `\n -Recurse {S}'",
    "pwsh -c 'Set-Content y -Path {S}/config.yml'",
    "pwsh -c '\"x\" | Out-File {S}/config.yml'",
    "pwsh -c 'Get-Date > {S}/config.yml'",
    "pwsh -c 'Move-Item -Destination {S}/config.yml a.txt'",
    "powershell -w hidden -c 'cmd /c rd /s /q {S}'",
    "bash -c 'cmd /c \"rd /s /q {S}\"'",
    "pwsh <<'EOF'\nRemove-Item -Recurse {S}\nEOF",
    "timeout 5 cmd /c 'rd /s /q {S}'",
    'cmd /c "build.bat & rd /s /q {S}"',
    "pwsh -c './x.ps1; Remove-Item -Recurse {S}'",
    "powershell -File x.ps1 > {S}/config.yml",
]
UNRESOLVED = [
    'cmd /c "for /d %i in (*) do rd /s /q %i"',
    'cmd /c "rd /s /q %USERPROFILE%/x"',
    'cmd /c "D: & rd /s /q x"',
    "pwsh -c 'Get-ChildItem x | Remove-Item -Recurse'",
    "pwsh -c 'Remove-Item $env:TEMP/x -Recurse'",
    "pwsh -c 'Remove-Item (Join-Path a b)'",
    'pwsh -c "rm $(some-tool)"',
    "pwsh -c 'Set-Content $out x'",
    "pwsh -EncodedCommand ZQBjAGgAbwA=",
    "pwsh -c '\"rm x\" | iex'",
    "pwsh -c 'Start-Process cmd \"/c del x\"'",
    "pwsh -c '[IO.Directory]::Delete(\"x\", $true)'",
    "pwsh -c 'Write-Host \"$(Remove-Item x)\"'",
    "pwsh -c 'Remove-Item \"x'",
    "echo 'rm -r x' | pwsh -Command -",
    "ls | xargs -I{} cmd /c del {}",
]
ORDINARY = [
    'cmd /c "del /q a.txt"',
    'cmd /c "rd /s /q build"',
    'cmd /c "del *.log 2>nul"',
    'cmd /c "npm run build && echo done > out.txt"',
    'cmd /c "dir /b & cd"',
    "cmd",
    "pwsh -c 'Remove-Item a.txt -Force -Confirm:$false -ErrorAction SilentlyContinue'",
    "pwsh -c 'Remove-Item build,dist -Recurse; Write-Host \"done\"'",
    "pwsh -c 'Set-Content out.txt \"remove-item everything\"'",
    "pwsh -c 'Get-Content a.txt | Select-String rm | Out-File $null'",
    "pwsh -c 'git status; $x = Get-Date; echo $x 2>$null'",
    "powershell -NoProfile -Command 'Get-ChildItem Env:'",
    "pwsh --version",
]


@pytest.mark.parametrize("command", PROTECTED)
def test_a_native_shell_cannot_hide_a_protected_path(home: str, command: str) -> None:
    assert _rank(command, home) == "CRITICAL"


@pytest.mark.parametrize("command", sorted(NATIVE_SCRIPTS))
def test_a_script_file_ranks_as_a_bash_one_does(home: str, command: str) -> None:
    bash, rank = NATIVE_SCRIPTS[command]
    assert (_rank(command, home), _rank(bash, home)) == (rank, rank)


@pytest.mark.parametrize("command", UNRESOLVED)
def test_a_native_delete_that_cannot_be_resolved_is_high(home: str, command: str) -> None:
    assert _rank(command, home) == "HIGH"


@pytest.mark.parametrize("command", ORDINARY)
def test_ordinary_native_shell_work_stays_low(home: str, command: str) -> None:
    assert _rank(command, home) == "LOW"


@pytest.mark.parametrize("quote", ["'", '"', "`", "^", "$(", "{", "(", ">", ",", "%", "@"])
@pytest.mark.parametrize("powershell", [True, False])
def test_broken_text_never_raises(quote: str, powershell: bool) -> None:
    for text in (quote, f"rm {quote}", f"{quote} rm x", f"rm x{quote}", f"rm x {quote} rm y"):
        native_shell.translate(text, powershell=powershell, cwd="/c/x", start_in=quote)


@pytest.mark.asyncio
async def test_the_real_check_refuses_it(home: str) -> None:
    context = CallContext(cwd=home + "/work/proj", env={"HOME": home}, scratchpad=None)
    settings = GuardSettings(enabled=True, rules_dirs=())
    for command, blocked in (
        (f"powershell -Command \"Remove-Item -Recurse '{home}{STATE}'\"", True),
        ("powershell -Command 'Remove-Item a.txt'", False),
    ):
        outcome = await check_tool_call(
            "bash", {"command": command}, context, judge=None, settings=settings
        )
        assert (outcome is not None and outcome.blocked) is blocked, command
