"""Guard's Windows verdicts on a real Windows filesystem and the real Git bash.

The simulated host in ``windows_host`` cannot say what NTFS answers for a file
ID, a junction or an 8.3 name, or which spellings Git for Windows' bash takes
to the same file. Classification only: no command here deletes anything but the
fixture's own files.
"""

from __future__ import annotations

import ntpath
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from local_operator.guardrails import classify, git_secrets, hostpath, provenance
from tests.unit.guardrails import windows_host as wh
from tests.unit.guardrails import windows_matrix

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="real Windows paths and bash")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The long, on-disk spelling: a runner's TEMP can be an 8.3 name.
    real = Path(os.path.realpath(tmp_path)) / "home"
    wh.populate(real)
    monkeypatch.setenv("HOME", str(real))
    monkeypatch.setenv("USERPROFILE", str(real))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(real / ".local-operator"))
    wh.clear_caches()
    yield str(real)
    wh.clear_caches()


def _bash(
    command: str, home: str, *, as_argument: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` in the shell ``lop`` uses: on stdin, or as ``-c`` text."""
    from local_operator.tools.builtin import resolve_bash_shell

    shell = resolve_bash_shell(None)
    return subprocess.run(
        [shell, "-c", command] if as_argument else [shell, "-s"],
        input=None if as_argument else command,
        cwd=os.path.join(home, "work", "proj"),
        env={**os.environ, "HOME": home},
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("spelling", sorted(wh.SPELLINGS))
def test_deletes_rank_as_on_macos(home: str, spelling: str) -> None:
    got = {
        tail: wh.verdict("rm -rf " + wh.SPELLINGS[spelling](home, tail), home).risk.name
        for tail in wh.DELETES
    }
    assert got == wh.DELETES


@pytest.mark.parametrize("spelling", sorted(wh.SPELLINGS))
def test_overwriting_another_transcript_is_critical(home: str, spelling: str) -> None:
    word = wh.SPELLINGS[spelling](home, wh.TRANSCRIPT)
    ranks = {form: wh.verdict(form.format(word), home).risk.name for form in wh.WRITES}
    assert set(ranks.values()) == {"CRITICAL"}, ranks


def test_the_real_bash_takes_each_spelling_to_the_same_file(home: str) -> None:
    """Why the table has these rows. (Git bash mounts no ``/cygdrive`` by
    default, and an admin share needs an administrator.)"""
    spellings = sorted({*wh.SPELLINGS} - {"cygdrive", "admin-share"})
    lines = [
        f"test -f {wh.SPELLINGS[spelling](home, wh.TRANSCRIPT)} "
        f"&& echo OK:{spelling} || echo FAIL:{spelling}"
        for spelling in spellings
    ]
    ran = _bash("\n".join(lines) + "\n", home)
    assert ran.returncode == 0, ran.stderr
    results = dict(line.split(":", 1)[::-1] for line in ran.stdout.splitlines() if ":" in line)
    failed = [
        (spelling, wh.SPELLINGS[spelling](home, wh.TRANSCRIPT))
        for spelling in spellings
        if results.get(spelling) != "OK"
    ]
    assert not failed, (failed, ran.stdout, ran.stderr)


_RECEIVED_PAYLOADS = (
    "a\\b",
    "a\\\\b",
    "a\\\\\\b",
    "a\\\\\\\\b",
    "a\\\\\\\\\\b",
    "a\\\\ b",
    'a\\"b',
    'a\\\\"b',
    'a\\\\\\"b',
    "a\\\\$b",
    "a\\\\\\$b",
    "\\\\?\\C:\\x",
    "a\\\\\nb",
)


def test_the_shell_receives_what_guard_says_it_does(home: str) -> None:
    """Pins ``hostpath.received``: single quotes print the text bash was given."""
    # Batch all payloads into one `bash -c` invocation: none of the payloads
    # contains `'`, the delimiter, or a trailing backslash, and Python's
    # `list2cmdline` escapes every `"` independently while MSYS2's backslash
    # collapse (`hostpath.received`) is purely local to each backslash run.
    delim = "__LOP_RECV_SEP__"
    script = f" ; printf %s {delim} ; ".join(
        f"printf %s '{payload}'" for payload in _RECEIVED_PAYLOADS
    )
    ran = _bash(script, home, as_argument=True)
    assert ran.returncode == 0, ran.stderr
    got = ran.stdout.split(delim)
    assert len(got) == len(_RECEIVED_PAYLOADS), (got, ran.stderr)
    for payload, actual in zip(_RECEIVED_PAYLOADS, got):
        single = f"printf %s '{payload}'"
        expected = hostpath.received(single)[len("printf %s '") : -1]
        assert actual == expected, (payload, actual, expected)


def test_text_the_command_line_unescapes_is_ranked_as_run(home: str) -> None:
    script = 'echo "a\\\\\\$(echo RAN)"'  # inert as written: an escaped backslash, then \\$
    assert "RAN)" in _bash(script, home).stdout
    assert _bash(script, home, as_argument=True).stdout.strip() == "a\\RAN"
    ranked = wh.verdict('echo "a\\\\\\$(rm -rf ~/.local-operator)"', home)
    assert ranked.risk.name == "CRITICAL"


def test_an_unquoted_backslash_never_ranks_low(home: str) -> None:
    ran = _bash("printf %s C:\\Users\\me", home)
    assert ran.stdout == "C:Usersme"
    assert wh.verdict("rm -rf C:\\Users\\me", home).risk.name == "HIGH"


def test_a_junction_does_not_hide_the_state_root(home: str) -> None:
    link = os.path.join(home, "work", "proj", "j")
    made = subprocess.run(
        ["cmd", "/c", "mklink", "/J", link, os.path.join(home, ".local-operator")],
        capture_output=True,
        text=True,
    )
    assert made.returncode == 0, made.stderr
    for command in ("rm -rf j/sessions", "rm -rf j/", f"echo x > j/sessions/{wh.OTHER}/{'t'}"):
        assert wh.verdict(command, home).risk.name == "CRITICAL", command


def test_a_real_mkdir_is_recorded_and_its_folder_may_go(home: str) -> None:
    env = {"HOME": home, "USERPROFILE": home}
    cwd = os.path.join(home, "work", "proj")
    pending = provenance.plan_creations("mkdir ~/made", cwd=cwd, env=env)
    assert pending is not None
    assert _bash("mkdir ~/made", home).returncode == 0
    target = os.path.join(home, "made")
    assert provenance.commit_creations(pending, session_id=wh.SID, env=env, scratchpad=None) == [
        target
    ]
    assert provenance.owned_record(target, wh.SID) is not None
    for word in ("~/made", target.replace("\\", "/"), f"'{target}'"):
        assert wh.verdict(f"rm -rf {word}", home).risk.name == "LOW", word
    assert wh.verdict("rm -rf ~/Documents", home).risk.name == "HIGH"


def test_volume_casing_is_probed_natively(home: str) -> None:
    assert classify._case_insensitive(home) is True
    assert classify._on_disk_case(home.swapcase()) in (None, classify.os.path.realpath(home))


@pytest.mark.parametrize("spelling", sorted(wh.NATIVE_SPELLINGS))
@pytest.mark.parametrize("shell", sorted(wh.NATIVE_SHELLS))
def test_native_shell_deletes_rank_as_rm_does(home: str, shell: str, spelling: str) -> None:
    form, spell = wh.NATIVE_SHELLS[shell], wh.NATIVE_SPELLINGS[spelling]
    got = {tail: wh.verdict(form.format(spell(home, tail)), home).risk.name for tail in wh.DELETES}
    assert got == wh.DELETES


@pytest.mark.parametrize("form", wh.NATIVE_WRITES)
def test_native_shell_overwrites_rank_as_bash_ones_do(home: str, form: str) -> None:
    for spelling, spell in wh.NATIVE_SPELLINGS.items():
        got = [
            wh.verdict(form.format(spell(home, tail)), home).risk.name
            for tail in (wh.TRANSCRIPT, "/.local-operator/config.yml", "/work/proj/out.txt")
        ]
        # ``mv`` onto a path with ``..`` in it is HIGH in plain bash, macOS included.
        plain = "HIGH" if spelling == "dot-dot" and "move" in form.lower() else "LOW"
        assert got == ["CRITICAL", "CRITICAL", plain], (spelling, form)


@pytest.mark.parametrize("shell", sorted(wh.NATIVE_SHELLS))
def test_the_real_native_shell_deletes_what_guard_ranked(home: str, shell: str) -> None:
    """Each form really deletes in ``cmd`` or PowerShell, so none is ranked for show."""
    program = "pwsh" if shell == "pwsh" else "powershell"
    if shell.startswith("p") and shutil.which(program) is None:
        pytest.skip(f"no {program} here")
    survivors = []
    for spelling, spell in wh.NATIVE_SPELLINGS.items():
        if shell.startswith("cmd") and spelling == "forward":
            continue  # ``cmd`` takes an unquoted ``/`` for a switch and refuses
        target = Path(home, "work", "proj", "gone")
        target.mkdir(exist_ok=True)
        (target / "f.txt").write_text("x")
        ran = _bash(wh.NATIVE_SHELLS[shell].format(spell(home, "/work/proj/gone")), home)
        if target.exists():
            survivors.append((spelling, ran.stdout[-200:], ran.stderr[-300:]))
    assert not survivors


def test_native_script_files_rank_as_bash_ones_do(home: str) -> None:
    want = {command: rank for command, (_bash_twin, rank) in wh.NATIVE_SCRIPTS.items()}
    assert {command: wh.verdict(command, home).risk.name for command in want} == want


def test_which_scripts_move_the_shell_that_runs_them(home: str) -> None:
    """Why a relative delete after ``./x.ps1`` is HIGH and after ``./x.bat`` is not."""
    proj = Path(home, "work", "proj")
    (proj / "move.ps1").write_text("Set-Location src")
    (proj / "move.bat").write_text("@cd src")

    def moved(command: str) -> bool:
        return _bash(command, home).stdout.strip().splitlines()[-1].endswith("src")

    policy = "powershell -NoProfile -ExecutionPolicy Bypass -Command"
    assert moved(f"{policy} './move.ps1; (Get-Location).Path'")
    assert not moved(f"{policy} './move.bat; (Get-Location).Path'")
    assert moved("cmd //c 'call move.bat & cd'")


@pytest.mark.parametrize("command", wh.REVIEWED)
def test_a_reviewed_bypass_ranks_as_bash_does(home: str, command: str) -> None:
    assert wh.verdict(command.replace("{H}", home), home).risk.name == wh.REVIEWED[command]


def test_everyday_development_stays_low(home: str) -> None:
    ranks = {c: wh.verdict(c, home).risk.name for c in wh.DEVELOPMENT}
    assert {c: rank for c, rank in ranks.items() if rank != "LOW"} == {}
    assert {wh.verdict(c, home).risk.name for c in wh.DEVELOPMENT_UNRESOLVED} == {"HIGH"}


#: Overwrites the first version missed, each aimed at ``victim.txt``.
_OVERWRITES = [
    "cmd //c 'copy /y nul victim.txt'",
    "cmd //c 'del /s /q victim.*'",
    "powershell -NoProfile -c 'New-Item -Path victim.txt -ItemType File -Force'",
    "powershell -NoProfile -c '\"y\" | Tee-Object -FilePath victim.txt'",
    "powershell -NoProfile -c 'Get-Process | Export-Csv victim.txt'",
    "powershell -NoProfile -c '$p = @{ Path = \"victim.txt\" }; Remove-Item @p'",
    "cmd //c 'if exist victim.txt @del /q victim.txt'",
]


@pytest.mark.parametrize("command", _OVERWRITES)
def test_a_reviewed_form_really_destroys_the_file(home: str, command: str) -> None:
    victim = Path(home, "work", "proj", "victim.txt")
    victim.write_text("precious")
    ran = _bash(command, home)
    assert not victim.exists() or b"precious" not in victim.read_bytes(), ran.stderr


_ADDRESSES = (f"{net}.{k}" for net in ("192.0.2", "198.51.100") for k in range(1, 255))


def _silent_server() -> str:
    """An address nobody answers; opening a share there takes Windows some 20 s.

    A new one each time: the system remembers a server that did not answer, and a
    second contact fails at once.
    """
    return next(_ADDRESSES)


@pytest.mark.parametrize("command", wh.REMOTE)
def test_rating_does_not_wait_for_a_server(home: str, command: str) -> None:
    command = command.replace("server.example", _silent_server())
    started = time.monotonic()
    wh.verdict(command, home)
    git_secrets.check_git_secret_leak(command, cwd=home + "\\work\\proj", env={"HOME": home})
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("kind", [*wh.LEADING_AWAY, *wh.STAYING])
def test_a_repository_is_only_read_on_this_machine(home: str, kind: str) -> None:
    project = Path(home, "work", "proj")
    rating = "HIGH" if kind in wh.LEADING_AWAY else "LOW"
    for name, command in {
        "a.git": "cd a.git && git commit -am x",
        "b.git": "git -C b.git push",
        "c.git": "rm -rf c.git",
    }.items():
        wh.make_repository(kind, project / name, f"//{_silent_server()}/share/x")
        started = time.monotonic()
        rated = wh.verdict(command, home).risk.name
        git_secrets.check_git_secret_leak(command, cwd=str(project), env={"HOME": home})
        assert time.monotonic() - started < 5, command
        wh.unlink_all(project)
        assert rated == rating or name == "c.git", command


def test_a_repository_inside_the_work_tree_is_not_followed(home: str) -> None:
    project = Path(home, "work", "proj")
    subprocess.run(["git", "init", "-q"], cwd=project, check=True, timeout=60)
    command = "git add -A && git commit -m x"
    assert wh.verdict(command, home).risk.name == "LOW"
    wh.make_repository("pointer", project / "src" / "part", f"//{_silent_server()}/share/x")
    started = time.monotonic()
    assert wh.verdict(command, home).risk.name == "HIGH"
    git_secrets.check_git_secret_leak(command, cwd=str(project), env={"HOME": home})
    assert time.monotonic() - started < 2.5  # git gives up on this one after 3 s


@pytest.mark.parametrize("command", wh.LINKED)
def test_a_link_to_a_share_is_not_followed(home: str, command: str) -> None:
    project = Path(home, "work", "proj")
    wh.make_links(project, f"\\\\{_silent_server()}\\share\\x")
    subprocess.run(["git", "init", "-q"], cwd=project, check=True, timeout=60)
    started = time.monotonic()
    wh.verdict(command, home)
    git_secrets.check_git_secret_leak(command, cwd=str(project), env={"HOME": home})
    took = time.monotonic() - started
    wh.unlink_all(project)
    assert took < 5


@pytest.mark.parametrize("family", windows_matrix.FAMILIES)
def test_no_combination_lowers_a_protected_target(home: str, family: str) -> None:
    assert windows_matrix.misses(home, family, lambda c: wh.verdict(c, home).risk.name) == []


def test_a_climb_past_the_root_stays_at_the_root(home: str) -> None:
    drive, rest = ntpath.splitdrive(home)
    above = drive + "\\..\\.." + rest + "\\.local-operator"
    for command in (
        f'cmd //c "rd /s /q {above}"',
        f"powershell -c 'Remove-Item -Recurse -Force {above}'",
    ):
        assert wh.verdict(command, home).risk.name == "CRITICAL", command


def test_a_cd_to_the_root_of_another_drive_reaches_that_root(home: str) -> None:
    root = next((f"{c}:\\" for c in "DEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{c}:\\")), None)
    if root is None:
        pytest.skip("no drive besides C:")
    project = Path(root) / f"r3-probe-proj-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    project.mkdir(exist_ok=True)
    env = {**os.environ, "HOME": home, "USERPROFILE": home}
    env["LOCAL_OPERATOR_CONFIG_DIR"] = os.path.join(home, ".local-operator")
    try:
        for command in ('cmd //c "cd \\ & rd /s /q ."', 'cmd //c "cd \\ & del /s /q *"'):
            verdict = classify.classify_bash(
                command, cwd=str(project), env=env, scratchpad=None, session_id=wh.SID
            )
            assert verdict.risk.name == "CRITICAL", command
    finally:
        project.rmdir()


def test_a_gitfile_replaced_after_the_row_is_not_the_recorded_one(home: str) -> None:
    tree = Path(home, "work", "tree")
    tree.mkdir()
    gitfile = tree / ".git"
    gitfile.write_text("gitdir: elsewhere\n")
    st = gitfile.stat()
    row = provenance.CreationRecord(
        str(tree), st.st_dev, st.st_ino, time.time(), wh.SID, "worktree", "", None
    )
    assert provenance._gitfile_predates_row(row, str(gitfile), gitfile.stat())
    time.sleep(0.05)  # past one tick of the coarse clock
    gitfile.unlink()
    gitfile.write_text("gitdir: elsewhere\n")
    assert not provenance._gitfile_predates_row(row, str(gitfile), gitfile.stat())
