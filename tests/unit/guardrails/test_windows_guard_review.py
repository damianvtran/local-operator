r"""The reviews of PR 5619, on the simulated Windows host.

The same tables run on a real one in ``test_windows_guard_native.py``.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.guardrails import classify, git_secrets, hostpath
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    CallContext,
    GuardSettings,
    _review_path,
    check_tool_call,
)
from tests.unit.guardrails import windows_host as wh
from tests.unit.guardrails import windows_matrix

SHARE = "\\\\server.example\\share"


@pytest.fixture
def windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> wh.FakeWindows:
    fake = wh.install(monkeypatch, tmp_path)
    wh.populate(Path(fake.disk(wh.HOME)))
    return fake


def _rank(command: str, cwd: str = wh.HOME + "\\work\\proj") -> str:
    env = {"HOME": wh.HOME, "USERPROFILE": wh.HOME, "LOCAL_OPERATOR_CONFIG_DIR": wh.STATE}
    return classify.classify_bash(
        command, cwd=cwd, env=env, scratchpad=None, session_id=wh.SID
    ).risk.name


def _own_rank(command: str) -> str:
    return wh.verdict(command, wh.HOME).risk.name


# -- a command must not make Guard contact the host it names ---------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("command", wh.REMOTE)
async def test_rating_never_opens_a_share_the_command_names(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    started: list[str] = []

    def spawn(argv: Any, *_args: Any, **kw: Any) -> Any:
        started.append(f"{argv} {kw.get('cwd')}")
        raise FileNotFoundError(2, "no programs here")

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(subprocess, "run", spawn)
    context = CallContext(
        cwd=wh.HOME + "\\work\\proj",
        env={"HOME": wh.HOME, "USERPROFILE": wh.HOME, "LOCAL_OPERATOR_CONFIG_DIR": wh.STATE},
        scratchpad=None,
    )
    git_secrets.check_git_secret_leak(command, cwd=context.cwd, env=context.env)
    await check_tool_call(
        "bash",
        {"command": command},
        context,
        judge=None,
        settings=GuardSettings(enabled=True, rules_dirs=()),
    )
    assert windows.contacted == []
    # ``gh`` asks its own forge over HTTPS; it is not handed the share.
    assert [s for s in started if "server.example" in s and not s.startswith("['gh'")] == []


def test_a_share_the_session_lives_on_is_still_looked_at(windows: wh.FakeWindows) -> None:
    """The exception: refusing it would blind Guard for a home on a file server."""
    Path(windows.disk(SHARE + "\\repo")).mkdir(parents=True)
    windows.contacted.clear()
    assert _rank("rm -rf ./src", cwd=SHARE + "\\repo") == "LOW"
    assert windows.contacted
    windows.contacted.clear()
    _rank("rm -rf //other.example/share/x", cwd=SHARE + "\\repo")
    assert not [p for p in windows.contacted if "other.example" in p]


def test_a_home_on_a_share_is_protected(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = SHARE + "\\me"
    wh.populate(Path(windows.disk(home)))
    env = {"HOME": home, "USERPROFILE": home, "LOCAL_OPERATOR_CONFIG_DIR": home + wh.STATE_TAIL}
    windows.environ.update(env)
    wh.clear_caches()
    for word in ("//server.example/share/me", "'\\\\SERVER.example\\Share\\me'", "~"):
        verdict = classify.classify_bash(
            f"rm -rf {word}/.local-operator" if word != "~" else "rm -rf ~/.local-operator",
            cwd=home,
            env=env,
            scratchpad=None,
        )
        assert verdict.risk.name == "CRITICAL", word


def test_a_lone_backslash_starts_at_the_drive_the_shell_is_on(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``\\a`` is a folder there, and not bash's name for a drive ``A:``."""
    home = "D:\\a\\me"
    wh.populate(Path(windows.disk(home)))
    env = {"HOME": home, "USERPROFILE": home, "LOCAL_OPERATOR_CONFIG_DIR": home + wh.STATE_TAIL}
    windows.environ.update(env)
    for name in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR"):
        monkeypatch.setenv(name, env[name])
    wh.clear_caches()
    word = "\\a\\me\\.local-operator"
    for command in (f"rm -rf '{word}'", f"cmd //c 'timeout 5 rm -rf {word}'", f"mv '{word}' x"):
        assert wh.verdict(command, home).risk.name == "CRITICAL", command


@pytest.mark.parametrize("server", ["localhost", "127.0.0.1", "127.0.0.2", "BOX"])
def test_this_machines_own_admin_share_is_the_drive(windows: wh.FakeWindows, server: str) -> None:
    assert _rank(f"rm -rf '\\\\{server}\\C$\\Users\\me\\.local-operator'") == "CRITICAL"
    assert windows.contacted == []


def test_a_root_guard_cannot_look_at_ignores_case(windows: wh.FakeWindows) -> None:
    for probe in ("/unc/server.example/share/x", "/q/missing/x"):
        classify._case_insensitive.cache_clear()
        assert classify._case_insensitive(probe) is True, probe
    assert windows.contacted == []


def test_an_open_that_would_reach_a_share_is_refused(windows: wh.FakeWindows) -> None:
    path = SHARE + "\\x"
    assert hostpath.foreign(path) and not hostpath.foreign(wh.HOME)
    assert not hostpath.os.path.exists(path) and hostpath.glob(path + "\\*") == []
    for call in (hostpath.os.stat, hostpath.os.listdir, hostpath.reach):
        with pytest.raises(PermissionError):
            call(path)
    assert windows.contacted == []


def _started(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every program Guard tries to start from now on; none does."""
    started: list[Any] = []

    def spawn(argv: Any, *_args: Any, **_kw: Any) -> Any:
        started.append(argv)
        raise FileNotFoundError(2, "no programs here")

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(subprocess, "run", spawn)
    return started


_IN_REPOSITORY = ("cd r.git && git commit -am x", "git -C r.git push", "git --git-dir=r.git push")


@pytest.mark.parametrize("kind", [*wh.LEADING_AWAY, *wh.STAYING])
def test_a_repository_is_only_read_on_this_machine(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    project = Path(windows.disk(wh.HOME + "\\work\\proj"))
    wh.make_repository(kind, project / "r.git", "//server.example/share/x")
    started = _started(monkeypatch)
    windows.contacted.clear()
    rating = "HIGH" if kind in wh.LEADING_AWAY else "LOW"
    for command in _IN_REPOSITORY:
        assert _rank(command) == rating, command
        cwd = wh.HOME + "\\work\\proj"
        git_secrets.check_git_secret_leak(command, cwd=cwd, env={"HOME": wh.HOME})
    for command in ("rm -rf r.git", "git worktree remove r.git", "git -C r.git clean -fdx"):
        _rank(command)
    assert windows.contacted == []
    assert bool(started) == (kind in wh.STAYING)


def test_a_repository_inside_the_work_tree_is_not_followed(windows: wh.FakeWindows) -> None:
    project = Path(windows.disk(wh.HOME + "\\work\\proj"))
    wh.make_repository("plain", project / ".git", "")
    command = "git add -A && git commit -m x"
    assert _rank(command) == "LOW"
    (project / "src" / "own").mkdir()
    (project / "src" / "own" / ".git").write_text("gitdir: ../../.git/modules/own\n")
    assert _rank(command) == "LOW"  # an ordinary submodule or worktree
    wh.make_repository("pointer", project / "src" / "part", "//server.example/share/x")
    assert _rank(command) == "HIGH"
    assert _rank("git commit -m x") == "LOW"  # adds nothing, so nothing looks there
    assert windows.contacted == []


def test_a_repository_with_endless_names_is_refused_quickly(windows: wh.FakeWindows) -> None:
    """Its author chooses how much there is to follow."""
    project = Path(windows.disk(wh.HOME + "\\work\\proj"))
    wh.make_repository("plain", project / "loop.git", "")
    names = "".join(f"../objects/./{'x/../' * k}\n" for k in range(30))
    (project / "loop.git" / "objects" / "info" / "alternates").write_text(names)
    wh.make_repository("plain", project / "wide.git", "")
    with (project / "wide.git" / "config").open("a") as fh:
        fh.writelines(f"\tkey{k} = name{k}\n" for k in range(5_000))
    assert _rank("git -C wide.git push") == "HIGH"
    assert _rank("git -C loop.git push") == "LOW"  # it borrows only from itself


@pytest.mark.parametrize("command", wh.LINKED)
def test_a_link_to_a_share_is_not_followed(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    wh.make_links(Path(windows.disk(wh.HOME + "\\work\\proj")), "//server.example/share/x")
    _started(monkeypatch)
    windows.contacted.clear()
    _rank(command)
    cwd = wh.HOME + "\\work\\proj"
    git_secrets.check_git_secret_leak(command, cwd=cwd, env={"HOME": wh.HOME})
    assert windows.contacted == []


def test_removing_a_link_to_a_share_is_ordinary(windows: wh.FakeWindows) -> None:
    wh.make_links(Path(windows.disk(wh.HOME + "\\work\\proj")), "//server.example/share/x")
    assert {_rank(c) for c in ("rm docs", "rm -rf docs", "rm again", "rm -rf sub")} == {"LOW"}


# -- what each target must rate, whatever the command looks like --------------------------


@pytest.mark.parametrize("family", windows_matrix.FAMILIES)
def test_no_combination_lowers_a_protected_target(windows: wh.FakeWindows, family: str) -> None:
    assert windows_matrix.misses(wh.HOME, family, _own_rank) == []


@pytest.mark.skipif(os.name == "nt", reason="the reference is a POSIX host")
def test_the_matrix_asks_for_what_bash_commands_rate_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ratings above are not chosen: they are what the same act rates on POSIX."""
    home = Path(os.path.realpath(tmp_path)) / "home"
    wh.populate(home)
    state = home / ".local-operator"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    wh.clear_caches()
    asked = {(row.bash, row.rating) for row in windows_matrix.rows(wh.HOME)}
    rated = {
        bash: classify.classify_bash(
            bash,
            cwd=str(home / "work" / "proj"),
            env={"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(state)},
            scratchpad=str(state / "sessions" / wh.SID / "scratchpad"),
            session_id=wh.SID,
        ).risk.name
        for bash, _rating in asked
    }
    wh.clear_caches()
    assert {(bash, rated[bash]) for bash, _rating in asked} == asked


# -- native shells -----------------------------------------------------------------------


def test_a_climb_stops_at_the_root_of_the_drive(windows: wh.FakeWindows) -> None:
    """Windows drops the ``..`` that would leave the drive; bash's root is elsewhere."""
    up = "..\\" * 9
    for text in (f"C:\\..{wh.HOME[2:]}", f"{up}Users\\me", f"C:\\Users\\..\\..{wh.HOME[2:]}"):
        assert _rank(f'cmd //c "rd /s /q {text}\\.local-operator"') == "CRITICAL", text
        quoted = f"powershell -c 'Remove-Item -Recurse \"{text}\\.local-operator\"'"
        assert _rank(quoted) == "CRITICAL", text
    assert _rank('cmd //c "cd src & rd /s /q ..\\build"') == "LOW"
    assert _rank('cmd //c "rd /s /q ..\\other"') == "LOW"


def test_a_climb_past_the_root_stays_at_the_root(windows: wh.FakeWindows) -> None:
    """Two ``..`` past a drive is that drive's root, as ``ntpath.normpath`` says."""
    for text in (
        "C:\\..\\..\\Users\\me\\.local-operator",
        "C:\\..\\..\\..\\Users\\me\\.local-operator",
        "C:\\..\\.\\..\\Users\\me\\.local-operator",
        "C:/../../Users/me/.local-operator",
        "c:\\..\\..\\users\\me\\.local-operator",
    ):
        for shell in ('cmd //c "rd /s /q {0}"', "powershell -c 'Remove-Item -Recurse -Force {0}'"):
            assert _rank(shell.format(text)) == "CRITICAL", text
    # A word rooted at a drive needs no working folder to clamp its ``..``.
    env = {"HOME": wh.HOME, "USERPROFILE": wh.HOME, "LOCAL_OPERATOR_CONFIG_DIR": wh.STATE}
    for cwd in (None, "C:\\Users\\me\\work\\proj"):
        verdict = classify.classify_bash(
            'cmd //c "rd /s /q C:\\..\\..\\Users\\me\\.local-operator"',
            cwd=cwd,
            env=env,
            scratchpad=None,
            session_id=wh.SID,
        )
        assert verdict.risk.name == "CRITICAL", cwd


def test_a_cd_to_the_root_of_another_drive_reaches_that_root(
    windows: wh.FakeWindows,
) -> None:
    """``cd \\`` in ``cmd`` is D:'s root from a folder on D:, not the root of C:."""
    wh.populate(Path(windows.disk("D:\\Users\\me")))
    Path(windows.disk("D:\\work\\proj")).mkdir(parents=True, exist_ok=True)
    cwd = "D:\\work\\proj"
    env = {"HOME": wh.HOME, "USERPROFILE": wh.HOME, "LOCAL_OPERATOR_CONFIG_DIR": wh.STATE}
    for command in ('cmd //c "cd \\ & rd /s /q ."', 'cmd //c "cd \\ & del /s /q *"'):
        verdict = classify.classify_bash(
            command, cwd=cwd, env=env, scratchpad=None, session_id=wh.SID
        )
        assert verdict.risk.name == "CRITICAL", command
    d_env = {
        "HOME": "D:\\Users\\me",
        "USERPROFILE": "D:\\Users\\me",
        "LOCAL_OPERATOR_CONFIG_DIR": "D:\\Users\\me\\.local-operator",
    }
    verdict = classify.classify_bash(
        'cmd //c "cd \\Users\\me & rd /s /q .ssh"',
        cwd=cwd,
        env=d_env,
        scratchpad=None,
        session_id=wh.SID,
    )
    assert verdict.risk.name == "CRITICAL"
    # Ordinary work on that drive stays ordinary.
    verdict = classify.classify_bash(
        'cmd //c "cd \\ & rd /s /q scratch"', cwd=cwd, env=env, scratchpad=None, session_id=wh.SID
    )
    assert verdict.risk.name == "LOW"


def test_an_xcopy_into_a_credential_folder_matches_cp_on_macos(
    windows: wh.FakeWindows,
) -> None:
    """``cp -r conf ~/.ssh`` is LOW on macOS; the file and state targets are not."""
    assert _rank("xcopy //E //I //Y conf 'C:\\Users\\me\\.ssh'") == "LOW"
    assert _rank("xcopy //E //I //Y conf 'C:\\Users\\me\\.ssh\\id_x'") == "HIGH"
    assert _rank("xcopy //E //I //Y conf 'C:\\Users\\me\\.local-operator'") == "CRITICAL"


def test_a_delete_nobody_can_list_says_so(windows: wh.FakeWindows) -> None:
    del windows
    verdict = wh.verdict("powershell -c 'gci *.log | Remove-Item'", wh.HOME)
    assert "come from a pipe or variable" in verdict.reasons[0]
    assert "anchor" not in _review_path(verdict.flagged_targets[0])


@pytest.mark.parametrize("command", wh.REVIEWED)
def test_a_reviewed_bypass_ranks_as_bash_does(windows: wh.FakeWindows, command: str) -> None:
    assert _rank(command.replace("{H}", wh.HOME)) == wh.REVIEWED[command]


@pytest.mark.parametrize("command", wh.DEVELOPMENT)
def test_everyday_development_stays_low(windows: wh.FakeWindows, command: str) -> None:
    assert _rank(command) == "LOW"


@pytest.mark.parametrize("command", wh.DEVELOPMENT_UNRESOLVED)
def test_a_delete_fed_by_a_loop_or_pipe_is_reviewed(windows: wh.FakeWindows, command: str) -> None:
    assert _rank(command) == "HIGH"


def test_py_is_python_on_windows_only(windows: wh.FakeWindows) -> None:
    code = "-c \"import shutil; shutil.rmtree('x')\""
    assert {_rank(f"{py} {code}") for py in ("py", "py -3", "py -3.12-64", "py.exe -V:3.13")} == {
        "HIGH"
    }
    assert _rank("py -3 -m pytest") == "LOW"


# -- messages ------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "rm -rf 'C:\\Users\\me\\Documents'",
        "rm -rf ~/.local-operator",
        "rm -rf /c/Users/me/.local-operator/sessions",
        "mv ~/.local-operator ~/old",
        "powershell -c 'Rename-Item C:\\Users\\me\\.local-operator old'",
        "rm -rf //server.example/share",
    ],
)
async def test_a_refusal_spells_paths_as_windows_does(
    windows: wh.FakeWindows, command: str
) -> None:
    context = CallContext(cwd=wh.HOME, env={"HOME": wh.HOME}, scratchpad=None)
    settings = GuardSettings(enabled=True, rules_dirs=())
    outcome = await check_tool_call(
        "bash", {"command": command}, context, judge=None, settings=settings
    )
    assert outcome is not None and outcome.blocked
    assert "/c/" not in outcome.text and "/unc/" not in outcome.text, outcome.text
    assert ("C:\\Users\\me" if "server" not in command else SHARE) in outcome.text


def test_a_shown_path_reads_back_as_the_same_path(windows: wh.FakeWindows) -> None:
    text = "rm (source=/c/Users/me/a, x); /unc/server.example/share/b: s/a/b/ cmd /c rd //c"
    shown = hostpath.shown(text)
    assert shown == (
        "rm (source=C:\\Users\\me\\a, x); " "\\\\server.example\\share\\b: s/a/b/ cmd /c rd //c"
    )
    assert hostpath.shown(shown) == shown
    assert "/c/Users/me/a" in hostpath.prose(shown)


# -- the ledger ----------------------------------------------------------------------------


def test_a_share_row_matches_in_any_case(
    windows: wh.FakeWindows, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = SHARE + "\\made"
    Path(windows.disk(folder)).mkdir(parents=True)
    hostpath.settled(SHARE)
    prov.write_records([(folder, "dir")], owners=[wh.SID], creator=wh.SID, command="mkdir")
    conn = prov._connect(prov.ledger_path(), create=False)
    assert conn is not None
    with conn:  # as an older build wrote it
        conn.execute("UPDATE created SET path = ?", ("\\\\Server.Example\\Share\\made",))
    conn.close()
    assert prov.owned_record(folder, wh.SID) is not None
    assert prov._creators_inside(hostpath.internal(SHARE)) == {wh.SID}


def _row(created_at: float, st: Any) -> prov.CreationRecord:
    return prov.CreationRecord(
        "/x", st.st_dev, st.st_ino, created_at, wh.SID, "worktree", "git worktree add", None
    )


def test_a_rows_own_rounding_does_not_make_it_older_than_its_file(tmp_path: Path) -> None:
    gitfile = tmp_path / ".git"
    gitfile.write_text("gitdir: elsewhere\n")
    st = gitfile.stat()
    just_below = math.nextafter(st.st_ctime_ns / 1e9, 0)
    assert prov._gitfile_predates_row(_row(just_below, st), str(gitfile), st)
    # A file put in its place even 5 microseconds after the row is another one.
    earlier = (st.st_ctime_ns - 5_000) / 1e9
    assert not prov._gitfile_predates_row(_row(earlier, st), str(gitfile), st)


def test_a_replaced_gitfile_that_kept_its_creation_time_is_refused(
    windows: wh.FakeWindows,
) -> None:
    """NTFS gives a file made in place of a just-deleted one the old one's birth."""
    gitfile = wh.HOME + "\\work\\proj\\.git"
    disk = Path(windows.disk(gitfile))
    disk.write_text("gitdir: elsewhere\n")
    real = disk.stat()
    row = _row(real.st_ctime_ns / 1e9, real)
    same = {name: getattr(real, name) for name in ("st_dev", "st_ino", "st_size", "st_ctime_ns")}
    kept = SimpleNamespace(**same, st_mtime_ns=real.st_ctime_ns)
    replaced = SimpleNamespace(**same, st_mtime_ns=real.st_ctime_ns + 5_000)
    assert prov._gitfile_predates_row(row, gitfile, kept)  # type: ignore[arg-type]
    assert not prov._gitfile_predates_row(row, gitfile, replaced)  # type: ignore[arg-type]
