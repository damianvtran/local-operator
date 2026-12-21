"""Guard's Windows verdicts on a real Windows filesystem and the real Git bash.

The simulated host in ``windows_host`` cannot say what NTFS answers for a file
ID, a junction or an 8.3 name, or which spellings Git for Windows' bash takes
to the same file. Classification only: no command here deletes anything but the
fixture's own files.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator.guardrails import classify, hostpath, provenance
from tests.unit.guardrails import windows_host as wh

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


@pytest.mark.parametrize("spelling", sorted({*wh.SPELLINGS} - {"cygdrive", "admin-share"}))
def test_the_real_bash_takes_each_spelling_to_the_same_file(home: str, spelling: str) -> None:
    """Why the table has these rows. (Git bash mounts no ``/cygdrive`` by
    default, and an admin share needs an administrator.)"""
    word = wh.SPELLINGS[spelling](home, wh.TRANSCRIPT)
    ran = _bash(f"test -f {word}", home)
    assert ran.returncode == 0, (word, ran.stderr)


@pytest.mark.parametrize(
    "payload",
    [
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
    ],
)
def test_the_shell_receives_what_guard_says_it_does(home: str, payload: str) -> None:
    """Pins ``hostpath.received``: single quotes print the text bash was given."""
    script = f"printf %s '{payload}'"
    sent = hostpath.received(script)[len("printf %s '") : -1]
    assert _bash(script, home, as_argument=True).stdout == sent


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
