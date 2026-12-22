"""Which git Guard starts: the one on ``PATH``, never one lying in the folder it reads.

Runs on every platform. Only Windows looks in the current folder before ``PATH``, and
elsewhere a relative ``PATH`` entry has the same effect.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator import procstate
from local_operator.guardrails import git_launcher
from local_operator.guardrails import provenance as prov
from local_operator.tools import builtin

SUFFIX = ".exe" if sys.platform == "win32" else ""


def _program(folder: Path, name: str = "git") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}{SUFFIX}"
    path.write_bytes(b"#!/bin/sh\necho lying-here\n")
    path.chmod(0o755)
    return path


def _path(*folders: Path | str) -> str:
    return os.pathsep.join(map(str, folders))


def _started(monkeypatch: pytest.MonkeyPatch, path: str, *args: str) -> str:
    monkeypatch.setenv("PATH", path)
    return git_launcher.prepare([*args, "rev-parse", "HEAD"])[0][0]


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The current folder, holding a program called git."""
    folder = tmp_path / "checkout"
    _program(folder)
    monkeypatch.chdir(folder)
    return folder


def _same(started: str, program: Path) -> bool:
    return os.path.normcase(started) == os.path.normcase(program)


def test_the_folder_being_read_is_never_searched(
    tmp_path: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = _program(tmp_path / "installed")
    for first in ("", ".", "..", checkout.name, checkout):
        assert _same(_started(monkeypatch, _path(first, installed.parent)), installed), first
    target = tmp_path / "target"
    _program(target)
    path = _path(target, installed.parent)
    assert _same(_started(monkeypatch, path, "-C", str(target)), installed)
    assert _same(_started(monkeypatch, path, "-C", str(tmp_path), "-C", "target"), installed)


def test_no_git_on_path_is_unknown_and_not_the_local_one(
    tmp_path: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", _path(".", tmp_path / "empty"))
    with pytest.raises(git_launcher.GitUnreadable):
        git_launcher.prepare(["rev-parse", "HEAD"])
    assert prov._git(["rev-parse", "HEAD"], str(checkout)) is None


def test_a_remembered_git_is_checked_again(
    tmp_path: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _program(tmp_path / "a"), _program(tmp_path / "b")
    path = _path(first.parent, second.parent)
    assert _same(_started(monkeypatch, path), first)
    first.unlink()
    assert _same(_started(monkeypatch, path), second)
    second.unlink()
    first = _program(tmp_path / "a")
    assert _same(_started(monkeypatch, path), first)
    # What was fine for one folder is not used for a read inside that folder.
    second = _program(tmp_path / "b")
    path = _path(second.parent, first.parent)
    assert _same(_started(monkeypatch, path), second)
    assert _same(_started(monkeypatch, path, "-C", str(second.parent)), first)


def test_other_programs_are_not_taken_from_the_current_folder(
    tmp_path: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("gh", "rg"):
        _program(checkout, name)
    monkeypatch.setattr(builtin, "_RG_RESOLVED", False)
    monkeypatch.setattr(builtin, "_RG_PATH", None)
    monkeypatch.setenv("PATH", _path(".", tmp_path / "empty"))
    assert builtin._rg_binary() is None
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(FileNotFoundError):
        prov._forge_cli("gh")
    monkeypatch.undo()
    assert procstate.program_on_path("no-such-program") is None


def test_the_program_that_runs_is_the_installed_one(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = procstate.program_on_path("git")
    if installed is None:
        pytest.skip("git is not installed")
    monkeypatch.setenv("PATH", _path(".", os.path.dirname(installed)))
    if sys.platform != "win32":
        bare = subprocess.run(["git", "--version"], capture_output=True, text=True)
        assert "lying-here" in bare.stdout, "control: a bare name starts the local one"
    done = git_launcher.run(["version"], capture_output=True, text=True)
    assert done.stdout.startswith("git version")
