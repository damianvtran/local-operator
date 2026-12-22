r"""Review round 1 of PR 5619, on the simulated Windows host.

The same tables run on a real one in ``test_windows_guard_native.py``.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.guardrails import classify, git_secrets, hostpath
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call
from tests.unit.guardrails import windows_host as wh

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


@pytest.mark.parametrize("server", ["localhost", "127.0.0.1", "127.0.0.2", "BOX"])
def test_this_machines_own_admin_share_is_the_drive(windows: wh.FakeWindows, server: str) -> None:
    assert _rank(f"rm -rf '\\\\{server}\\C$\\Users\\me\\.local-operator'") == "CRITICAL"
    assert windows.contacted == []


def test_an_open_that_would_reach_a_share_is_refused(windows: wh.FakeWindows) -> None:
    path = SHARE + "\\x"
    assert hostpath.foreign(path) and not hostpath.foreign(wh.HOME)
    assert not hostpath.os.path.exists(path) and hostpath.glob(path + "\\*") == []
    for call in (hostpath.os.stat, hostpath.os.listdir, hostpath.reach):
        with pytest.raises(PermissionError):
            call(path)
    assert windows.contacted == []


# -- native shells -----------------------------------------------------------------------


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
