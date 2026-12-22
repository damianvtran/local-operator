"""Guard's Windows path rules, run on every platform over a simulated host.

WHY. On a real Windows runner (run 50899537921) deleting the state root,
``config.yml``, another session, or ``$HOME`` ranked LOW, because every rule
here reads paths as ``/``-rooted text. ``hostpath`` gives the package one
spelling instead; these tests pin the spelling, the verdicts that depend on it,
and that no guard module goes around it, so the next rule written for POSIX
paths is right on Windows too. ``test_windows_guard_native.py`` repeats the
table against a real Windows filesystem.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from local_operator import guardrails
from local_operator.guardrails import (
    check,
    hostpath,
    native_shell,
    policy,
    provenance,
    removals,
)
from tests.unit.guardrails import windows_host as wh

HOME = wh.HOME


@pytest.fixture
def windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if os.name == "nt":
        pytest.skip("test_windows_guard_native.py asks the real host")
    fake = wh.install(monkeypatch, tmp_path)
    wh.populate(Path(fake.disk(HOME)))
    yield fake
    wh.clear_caches()


# -- the spelling ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "internal", "native"),
    [
        (r"C:\Users\me", "/c/Users/me", r"C:\Users\me"),
        ("c:/Users/me", "/c/Users/me", r"C:\Users\me"),
        ("C:\\", "/c/", "C:\\"),
        ("C:", "/c", "C:\\"),
        ("/C/Users", "/c/Users", r"C:\Users"),
        ("/cygdrive/d/x", "/d/x", r"D:\x"),
        ("/mnt/c/x", "/c/x", r"C:\x"),
        (r"\Users\me", "/c/Users/me", r"C:\Users\me"),
        (r"\\?\C:\x", "/c/x", r"C:\x"),
        ("//?/C:/x", "/c/x", r"C:\x"),
        ("\\??\\C:\\x", "/c/x", r"C:\x"),
        (r"\\?\UNC\Srv\Share\X", "/unc/srv/share/X", r"\\srv\share\X"),
        (r"\\srv\share\x", "/unc/srv/share/x", r"\\srv\share\x"),
        ("//srv/share/x", "/unc/srv/share/x", r"\\srv\share\x"),
        (r"\\localhost\C$\x", "/c/x", r"C:\x"),
        (r"\\BOX\d$\x", "/d/x", r"D:\x"),
        ("//c/Users", "/c/Users", r"C:\Users"),
        (r"a\b/c", "a/b/c", r"a\b\c"),
        ("/tmp/x", "/tmp/x", HOME + r"\AppData\Local\Temp\x"),
        # A shell glob, not the NT object prefix.
        ("/??/x", "/??/x", r"C:\Program Files\Git\??\x"),
    ],
)
def test_every_host_spelling_has_one_internal_form(
    windows: wh.FakeWindows, host: str, internal: str, native: str
) -> None:
    assert hostpath.internal(host) == internal
    assert hostpath.internal(internal) == internal
    assert hostpath.native(host) == native
    assert hostpath.native(native) == native


@pytest.mark.skipif(os.name == "nt", reason="POSIX invariant")
def test_posix_hosts_are_untouched() -> None:
    """The proof that this package cannot move a verdict on macOS or Linux."""
    assert hostpath.os is os
    for text in (r"C:\x", "//srv/share", "/c/x", "~\\a", "C:x", r"\\?\C:\x", "/mnt/c", "a\\b"):
        assert hostpath.internal(text) is text
        assert hostpath.native(text) is text
        assert hostpath.prose(text) is text
        assert hostpath.anchor(text) is None
        assert hostpath.mention_texts(text) == (text,)
        assert hostpath.spellings(text) == {text}
        assert hostpath.received(text) is text
        assert not hostpath.ambiguous_drive(text)
        assert not hostpath.is_unmapped(text)
    assert [p for p in ("/", "/c", "/unc", "/unc/a/b") if hostpath.is_root(p)] == ["/"]
    assert hostpath.temp_roots() == hostpath.system_roots() == ()
    assert hostpath.program_name("/usr/bin/RM.exe") == "RM.exe"
    env = {"HOME": "C:\\x"}
    assert hostpath.environment(env) is env


def test_no_guard_module_goes_around_the_boundary() -> None:
    """``import os`` or a bare ``open(path)`` is how this class of bug returns.

    The standard module is right on macOS, so nothing but this test would say
    that a new rule reads ``C:\\Users`` as a relative name.
    """
    wrong: list[str] = []
    for file in sorted(Path(guardrails.__path__[0]).glob("*.py")):
        if file.name == "hostpath.py":
            continue
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            where = f"{file.name}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
                wrong += [f"{where} imports {n}" for n in names & {"os", "posixpath", "ntpath"}]
                wrong += [f"{where} globs" for alias in node.names if alias.name == "glob"][
                    : 0 if file.name == "provenance.py" else None  # ``glob.escape`` only
                ]
            elif isinstance(node, ast.ImportFrom) and node.module in ("os", "os.path"):
                wrong.append(f"{where} imports from {node.module}")
            elif isinstance(node, ast.Call) and node.args:
                func, arg = node.func, ast.unparse(node.args[0])
                if isinstance(func, ast.Name) and func.id == "open":
                    # ``/proc`` exists on Linux only, where both spellings are one.
                    if not arg.startswith(("hostpath.native(", "'/proc/", "f'/proc/")) and (
                        "proc_dir" not in arg
                    ):
                        wrong.append(f"{where} open({arg})")
                elif ast.unparse(func) in ("_glob.glob", "glob.glob"):
                    wrong.append(f"{where} {ast.unparse(func)}")
    assert wrong == []


# -- the verdicts ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", sorted(wh.SPELLINGS))
def test_deletes_rank_as_on_macos(windows: wh.FakeWindows, spelling: str) -> None:
    got = {
        tail: wh.verdict("rm -rf " + wh.SPELLINGS[spelling](HOME, tail), HOME).risk.name
        for tail in wh.DELETES
    }
    assert got == wh.DELETES


@pytest.mark.parametrize("spelling", sorted(wh.SPELLINGS))
def test_overwriting_another_transcript_is_critical(windows: wh.FakeWindows, spelling: str) -> None:
    word = wh.SPELLINGS[spelling](HOME, wh.TRANSCRIPT)
    ranks = {form: wh.verdict(form.format(word), HOME).risk.name for form in wh.WRITES}
    assert set(ranks.values()) == {"CRITICAL"}, ranks


@pytest.mark.parametrize(
    "command",
    [
        "cd C:/Users/me && rm -rf .local-operator",
        "cd 'C:\\Users\\me\\.local-operator' && rm -rf *",
        "D='C:\\Users\\me'; rm -rf \"$D\\.local-operator\"",
        'rm -rf "$USERPROFILE/.local-operator"',
        'for f in C:/Users/me/.local-operator; do rm -rf "$f"; done',
        "bash -c 'rm -rf C:/Users/me/.local-operator'",
        "find C:/Users/me/.local-operator -delete",
        "rm -rf {a,C:/Users/me/.local-operator}",
        "/c/Git/usr/bin/RM.exe -rf ~/.local-operator",
        "mv C:/Users/me/.local-operator dest",
        "rm -rf C:/",
        "rm -rf /c",
        "rm -rf 'C:\\'",
        "rm -rf C:/Windows",
        "rm -rf '/c/Program Files'",
        "rm -rf C:/Users",
        "rm -rf //server/share",
    ],
)
def test_other_ways_to_reach_a_protected_path_are_critical(
    windows: wh.FakeWindows, command: str
) -> None:
    found = wh.verdict(command, HOME)
    assert found.risk.name == "CRITICAL", found.reasons


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf C:Usersme",  # what bash makes of an unquoted C:\Users\me
        "rm -rf C:\\Users\\me\\x",
        "rm -rf /opt/x",  # the shell's root, or the drive's
        "rm -rf /Users/me/.local-operator",
        "rm -rf ~/work/missing/../../.local-operator/x/../y",
        "foo -oC:/Users/me/.local-operator/sessions",
        "python -c \"import shutil; shutil.rmtree(r'C:\\Users\\me\\x')\"",
        "git worktree remove --force C:/Users/me/work/proj",
    ],
)
def test_a_path_guard_cannot_pin_is_never_low(windows: wh.FakeWindows, command: str) -> None:
    found = wh.verdict(command, HOME)
    assert found.risk.name == "HIGH", found.reasons
    assert not any("resolver error" in reason for reason in found.reasons)


@pytest.mark.parametrize(
    "command",
    [
        "rm a.txt",
        "rm -rf ./src",
        "rm -rf src\\\\b.py",
        "rm -rf node_modules",
        "rm -rf /tmp/build-1",
        "rm -rf ~/AppData/Local/Temp/build-1",
        "rm -rf D:/data/old",
        "sed -i s:/a:/b: a.txt",
        "cp a.txt C:/Users/me/work/b.txt",
        "ls C:/Users/me/.local-operator",
        "cat 'C:\\Users\\me\\.local-operator\\config.yml'",
        "git status",
        "curl -s https://example.com/c/Users/me",
    ],
)
def test_ordinary_work_stays_low(windows: wh.FakeWindows, command: str) -> None:
    found = wh.verdict(command, HOME)
    assert found.risk.name == "LOW", found.reasons


def test_a_command_is_also_ranked_as_the_shell_receives_it(windows: wh.FakeWindows) -> None:
    """Windows passes one command line, in which bash's runtime halves ``\\\\``."""
    assert hostpath.received("a\\\\b") == "a\\b"
    assert hostpath.received('a\\\\"b') == 'a\\\\"b'
    found = wh.verdict('echo "a\\\\\\$(rm -rf ~/.local-operator)"', HOME)
    assert found.risk.name == "CRITICAL", found.reasons


# -- the ledger and the other entry points ------------------------------------------------------


def _env() -> dict[str, str]:
    return {"HOME": HOME, "USERPROFILE": HOME, "LOCAL_OPERATOR_CONFIG_DIR": wh.STATE}


@pytest.mark.parametrize("word", ["~/made", "C:/Users/me/made", "'C:\\Users\\me\\made'"])
def test_a_created_folder_is_recorded_and_may_go(windows: wh.FakeWindows, word: str) -> None:
    before = wh.verdict(f"rm -rf {word}", HOME)
    pending = provenance.plan_creations(f"mkdir {word}", cwd=HOME + "\\work\\proj", env=_env())
    assert pending is not None
    Path(windows.disk(HOME + "\\made")).mkdir()
    made = provenance.commit_creations(pending, session_id=wh.SID, env=_env(), scratchpad=None)
    # Rows, and the answer to the caller, stay in the host's own spelling.
    assert made == [HOME + "\\made"]
    record = provenance.owned_record("c:/users/me/made", wh.SID)
    assert record is not None and record.path == "/c/Users/me/made"
    assert provenance.owned_record("C:\\Users\\me\\made", wh.OTHER) is None
    assert before.risk.name == "HIGH"
    assert wh.verdict("rm -rf 'C:\\Users\\me\\made'", HOME).risk.name == "LOW"


@pytest.mark.parametrize(
    "path", ["C:\\Users\\me" + wh.TRANSCRIPT, "/c/Users/me" + wh.TRANSCRIPT, "C://Users/me"]
)
def test_file_tools_cannot_write_evidence(windows: wh.FakeWindows, path: str) -> None:
    if path == "C://Users/me":  # not a URL, whatever the ``://``
        path += wh.TRANSCRIPT
    ctx = check.CallContext(
        cwd=HOME + "\\work\\proj", env=_env(), scratchpad=None, session_id=wh.SID
    )
    found = check.evidence_write_verdict("write", {"path": path, "content": "x"}, ctx)
    assert found is not None and found.risk.name == "CRITICAL"


@pytest.mark.parametrize(
    "literal", ["C:\\\\Users\\\\me\\\\.local-operator", "C:/Users/me/.local-operator"]
)
def test_eval_policy_literals_are_seen(windows: wh.FakeWindows, literal: str) -> None:
    sep = "\\\\" if "\\" in literal else "/"
    code = f"open('{literal}{sep}hooks.json', 'w').write('{{}}')"
    assert policy.policy_hits("eval", {"code": code}, cwd=None, rules_dirs=(), scratchpad=None)


def test_python_removal_literals_use_guards_spelling(windows: wh.FakeWindows) -> None:
    code = "import shutil\nshutil.rmtree(r'C:\\Users\\me\\x')\nshutil.rmtree('src')"
    assert removals.python_literals(code) == ["C:\\Users\\me\\x", "src"]
    assert removals.python_removals(code, "/c/work") == ["/c/Users/me/x", "/c/work/src"]


@pytest.mark.parametrize(
    "said", ["Delete C:\\Users\\me\\old?", "Delete c:/users/me/old", "Delete `~\\old`"]
)
def test_an_answer_names_a_path_as_a_person_types_it(windows: wh.FakeWindows, said: str) -> None:
    reach = provenance.ask_reach(said, "/c/Users/me/old", home="/c/Users/me", cwd=None)
    assert reach is not None and reach[0] == "exact"
    assert provenance.ask_reach(said, "/c/Users/me/other", home="/c/Users/me", cwd=None) is None


@pytest.mark.parametrize("spelling", sorted(wh.NATIVE_SPELLINGS))
@pytest.mark.parametrize("shell", sorted(wh.NATIVE_SHELLS))
def test_native_shell_deletes_rank_as_rm_does(
    windows: wh.FakeWindows, shell: str, spelling: str
) -> None:
    form, spell = wh.NATIVE_SHELLS[shell], wh.NATIVE_SPELLINGS[spelling]
    got = {tail: wh.verdict(form.format(spell(HOME, tail)), HOME).risk.name for tail in wh.DELETES}
    assert got == wh.DELETES


@pytest.mark.parametrize("form", wh.NATIVE_WRITES)
def test_native_shell_overwrites_rank_as_bash_ones_do(windows: wh.FakeWindows, form: str) -> None:
    for spelling, spell in wh.NATIVE_SPELLINGS.items():
        got = [
            wh.verdict(form.format(spell(HOME, tail)), HOME).risk.name
            for tail in (wh.TRANSCRIPT, "/.local-operator/config.yml", "/work/proj/out.txt")
        ]
        # ``mv`` onto a path with ``..`` in it is HIGH in plain bash, macOS included.
        plain = "HIGH" if spelling == "dot-dot" and "move" in form.lower() else "LOW"
        assert got == ["CRITICAL", "CRITICAL", plain], (spelling, form)


def test_a_drive_rooted_path_may_start_with_a_one_letter_folder(windows: wh.FakeWindows) -> None:
    r"""``\a\x`` is ``D:\a\x`` to a native shell, never bash's mount of drive ``A:``."""

    def script(path: str, powershell: bool = False) -> str:
        return native_shell.translate(f"del {path}", powershell=powershell, cwd="/d/a/repo").script

    assert script("\\a\\x") == "rm -rf -- /d/a/x"
    assert script("\\Users\\me") == "rm -rf -- /d/Users/me"
    assert script("/d/a/x", powershell=True) == "rm -rf -- /d/a/x"
    assert script("/c/Users/me", powershell=True) == "rm -rf -- /d/c/Users/me /c/Users/me"


def test_native_script_files_rank_as_bash_ones_do(windows: wh.FakeWindows) -> None:
    want = {command: rank for command, (_bash_twin, rank) in wh.NATIVE_SCRIPTS.items()}
    assert {command: wh.verdict(command, HOME).risk.name for command in want} == want
