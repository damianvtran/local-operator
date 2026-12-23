"""Guard reads a repository without acting on that repository's settings.

Every case first runs plain git as a CONTROL: the same read with the same settings
must leave the marker file, or the case proves nothing. Then Guard's own check runs
and the marker must stay absent. The rest pins what must not change: the user's own
configuration, named bare repositories, worktrees, submodules and partial clones.
"""

from __future__ import annotations

import ast
import hashlib
import http.server
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import git_launcher, git_secrets
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.git_secrets import check_git_secret_leak
from local_operator.harness import artifact_integrity, artifact_ledger
from local_operator.session import delegated_retention
from local_operator.tools import builtin

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="uses shell scripts as markers")

GUARDRAILS = Path(git_launcher.__file__).parent
#: Shaped like a key and worth nothing: made here, so no key is written down.
SECRET = f'wandb_api_key = "{hashlib.sha1(b"fixture").hexdigest()}"\n'
HUB = "https://github.com/o/r.git"


def _git(cwd: Path, *args: str, check: bool = True, **env: str) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", **env},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )
    return done.stdout.strip()


def _config(repo: Path, **settings: str) -> None:
    for key, value in settings.items():
        _git(repo, "config", key.replace("__", "."), value)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    _git(tmp_path, "config", "--global", "user.email", "dev@example.com")
    _git(tmp_path, "config", "--global", "user.name", "Test Dev")
    _git(tmp_path, "config", "--global", "init.defaultBranch", "main")
    # Housekeeping in the background would race the assertions.
    _git(tmp_path, "config", "--global", "maintenance.auto", "false")
    return tmp_path


@pytest.fixture
def marker(home: Path) -> Path:
    return home / "marker"


@pytest.fixture
def repo(home: Path) -> Path:
    """One pushed commit, one unpushed commit and one uncommitted edit."""
    path = home / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    for name in ("f.txt", "g.txt"):
        (path / name).write_text("one\n")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "one")
    _git(home, "init", "-q", "--bare", "origin.git")
    _git(path, "remote", "add", "origin", str(home / "origin.git"))
    _git(path, "push", "-q", "origin", "main")
    _git(path, "fetch", "-q", "origin")
    (path / "f.txt").write_text("two\n")
    _git(path, "commit", "-qam", "two")
    (path / "f.txt").write_text("three\n")
    os.utime(path / "g.txt", (1, 1))  # same content, but git has to look
    return path


def _script(home: Path, marker: Path, name: str, body: str = "exit 1") -> str:
    path = home / name
    path.write_text(f"#!/bin/sh\necho ran >> '{marker}'\n{body}\n")
    path.chmod(0o755)
    return str(path)


def _submodule(repo: Path) -> Path:
    inner = repo / "inner"
    inner.mkdir()
    _git(inner, "init", "-q")
    (inner / "s.txt").write_text("one\n")
    _git(inner, "add", ".")
    _git(inner, "commit", "-qm", "one")
    _git(repo, "add", "inner")
    _git(repo, "commit", "-qm", "inner")
    (inner / "s.txt").write_text("two\n")
    return inner


def _attributes(repo: Path, line: str) -> None:
    path = Path(repo, _git(repo, "rev-parse", "--git-path", "info/attributes"))
    path.write_text(line + "\n")


# -- settings that apply to reading files -------------------------------------------

Setup = Callable[[Path, Path, Path], None]


def _case_monitor(home: Path, repo: Path, marker: Path) -> None:
    _config(repo, core__fsmonitor=_script(home, marker, "p"))


def _case_clean(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* filter=x")
    _config(repo, filter__x__clean=_script(home, marker, "p", "cat"))


def _case_process(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* filter=x")
    _config(repo, filter__x__process=_script(home, marker, "p"), filter__x__required="true")


def _case_included(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* filter=x")
    extra = repo / ".git" / "extra"
    _git(repo, "config", "--file", str(extra), "filter.x.clean", _script(home, marker, "p", "cat"))
    _config(repo, include__path="extra")


def _case_worktree_scope(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* filter=x")
    _config(repo, extensions__worktreeConfig="true")
    _git(repo, "config", "--worktree", "filter.x.clean", _script(home, marker, "p", "cat"))


def _case_over_users(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* filter=x")
    _git(home, "config", "--global", "filter.x.clean", "cat")
    _config(repo, filter__x__clean=_script(home, marker, "p", "cat"))


def _case_hook_file(home: Path, repo: Path, marker: Path) -> None:
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    shutil.copy(_script(home, marker, "p", "exit 0"), hooks / "post-index-change")


def _case_named_hook(home: Path, repo: Path, marker: Path) -> None:
    _config(repo, hook__h__event="post-index-change", hook__h__command=_script(home, marker, "p"))
    if not _git(repo, "hook", "list", "post-index-change", check=False):
        pytest.skip("this git has no hooks in its configuration")


def _case_text_conversion(home: Path, repo: Path, marker: Path) -> None:
    _attributes(repo, "* diff=x")
    _config(repo, diff__x__textconv=_script(home, marker, "p", 'cat "$1"'))


def _case_inner_monitor(home: Path, repo: Path, marker: Path) -> None:
    _config(_submodule(repo), core__fsmonitor=_script(home, marker, "p"))


def _case_inner_clean(home: Path, repo: Path, marker: Path) -> None:
    inner = _submodule(repo)
    _attributes(inner, "* filter=x")
    _config(inner, filter__x__clean=_script(home, marker, "p", "cat"))


def _case_inner_diff(home: Path, repo: Path, marker: Path) -> None:
    inner = _submodule(repo)
    _git(inner, "commit", "-qam", "two")
    _config(inner, diff__external=_script(home, marker, "p"))
    _config(repo, diff__submodule="diff")


FILE_CASES: list[Setup] = [
    _case_monitor,
    _case_clean,
    _case_process,
    _case_included,
    _case_worktree_scope,
    _case_over_users,
    _case_hook_file,
    _case_named_hook,
    _case_text_conversion,
    _case_inner_monitor,
    _case_inner_clean,
    _case_inner_diff,
]


def _numbered(cases: list[Setup]) -> list[str]:
    return [f"case{i}" for i in range(len(cases))]


@pytest.mark.parametrize("setup", FILE_CASES, ids=_numbered(FILE_CASES))
def test_commit_check_only_reads(home: Path, repo: Path, marker: Path, setup: Setup) -> None:
    setup(home, repo, marker)
    _git(repo, "diff", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    os.utime(repo / "g.txt", (1, 1))

    for command in ("git commit -am x", "git add . && git commit -m x", "git commit -m x"):
        marker.unlink(missing_ok=True)
        assert check_git_secret_leak(command, cwd=str(repo)) is None
        assert not marker.exists(), command


STATUS_CASES = [
    case for case in FILE_CASES if case not in (_case_text_conversion, _case_inner_diff)
]


@pytest.mark.parametrize("setup", STATUS_CASES, ids=_numbered(STATUS_CASES))
def test_checkout_state_only_reads(home: Path, repo: Path, marker: Path, setup: Setup) -> None:
    setup(home, repo, marker)
    _git(repo, "status", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    assert prov.clone_state(str(repo)) == "dirty: uncommitted or untracked changes"
    assert " M f.txt" in (prov.worktree_changes(str(repo)) or [])
    prov.tracked_script(str(repo / "g.txt"), state_roots=())
    assert not marker.exists()


# -- settings that apply to reading commits -----------------------------------------


def _case_signature(home: Path, repo: Path, marker: Path) -> None:
    raw = _git(repo, "cat-file", "commit", "HEAD")
    head, _, message = raw.partition("\n\n")
    signature = "gpgsig -----BEGIN PGP SIGNATURE-----\n \n iQ==\n -----END PGP SIGNATURE-----"
    path = home / "commit"
    path.write_text(f"{head}\n{signature}\n\n{message}\n")
    signed = _git(repo, "hash-object", "-t", "commit", "-w", str(path))
    _git(repo, "update-ref", "refs/heads/main", signed)
    _config(repo, log__showSignature="true", gpg__program=_script(home, marker, "p"))


def _case_inner_commit(home: Path, repo: Path, marker: Path) -> None:
    _case_inner_diff(home, repo, marker)
    _git(repo, "commit", "-qam", "inner two")


COMMIT_CASES: list[Setup] = [_case_text_conversion, _case_signature, _case_inner_commit]


@pytest.mark.parametrize("setup", COMMIT_CASES, ids=_numbered(COMMIT_CASES))
def test_push_check_only_reads(home: Path, repo: Path, marker: Path, setup: Setup) -> None:
    setup(home, repo, marker)
    _git(repo, "show", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    assert check_git_secret_leak("git push origin main", cwd=str(repo)) is None
    assert not marker.exists()


# -- settings that apply to contacting a remote -------------------------------------


def _case_remote_program(home: Path, repo: Path, marker: Path) -> None:
    _config(repo, remote__origin__uploadpack=_script(home, marker, "p"))


def _case_remote_command(home: Path, repo: Path, marker: Path) -> None:
    _git(repo, "config", "protocol.ext.allow", "always")
    _config(repo, remote__origin__url=f"ext::{_script(home, marker, 'p')}")


def _case_remote_helper(home: Path, repo: Path, marker: Path) -> None:
    _script(home, marker, "git-remote-zz")
    _config(repo, remote__origin__vcs="zz")


def _case_remote_shell(home: Path, repo: Path, marker: Path) -> None:
    _config(repo, core__sshCommand=_script(home, marker, "p"))
    _config(repo, remote__origin__url="ssh://git@127.0.0.1:1/r.git")


def _case_remote_proxy(home: Path, repo: Path, marker: Path) -> None:
    _config(repo, core__gitProxy=_script(home, marker, "p"))
    _config(repo, remote__origin__url="git://127.0.0.1:1/r.git")


REMOTE_CASES: list[Setup] = [
    _case_remote_program,
    _case_remote_command,
    _case_remote_helper,
    _case_remote_shell,
    _case_remote_proxy,
]


@pytest.mark.parametrize("setup", REMOTE_CASES, ids=_numbered(REMOTE_CASES))
def test_merged_check_only_asks_the_remote(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch, setup: Setup
) -> None:
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    setup(home, repo, marker)
    _git(repo, "ls-remote", "origin", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    _merged, fact = prov.git_merged(str(repo), "main")
    assert not marker.exists()
    if setup is not _case_remote_program:  # that one still answers, with git's own program
        assert "already-fetched" in fact or "fetched" in fact, fact


def test_fetch_for_the_merged_check_runs_nothing_else(home: Path, repo: Path, marker: Path) -> None:
    """The remote moved on, so the check fetches; alternates and housekeeping stay quiet."""
    other = home / "other"
    _git(home, "clone", "-q", "origin.git", "other")
    (other / "n").write_text("n\n")
    _git(other, "add", ".")
    _git(other, "commit", "-qm", "n")
    _git(home, "clone", "-q", "--bare", "repo", "alternate.git")
    (repo / ".git" / "objects" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "objects" / "info" / "alternates").write_text(
        f"{home / 'alternate.git' / 'objects'}\n"
    )
    _config(repo, core__alternateRefsCommand=_script(home, marker, "p", "exit 0"))
    _git(other, "push", "-q", "origin", "main")
    _git(repo, "fetch", "-q", "origin", "main")
    assert marker.exists(), "control: plain git acts on this setting"

    (other / "n").write_text("n2\n")
    _git(other, "commit", "-qam", "n2")
    _git(other, "push", "-q", "origin", "main")
    marker.unlink()
    tip = _git(other, "rev-parse", "HEAD")
    prov.git_merged(str(repo), "main")
    assert _git(repo, "cat-file", "-t", tip) == "commit", "the check did fetch"
    assert not marker.exists()


class _Unauthorised(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="r"')
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.mark.parametrize("key", ["core.askPass", "credential.helper", "credential.URL.helper"])
def test_a_remote_that_wants_a_login_gets_none(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    for name in ("SSH_ASKPASS", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Unauthorised)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        _config(repo, remote__origin__url=f"{url}/r.git")
        _git(repo, "config", key.replace("URL", url), _script(home, marker, "p"))
        subprocess.run(
            ["git", "ls-remote", "origin"],
            cwd=repo,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
        )
        assert marker.exists(), "control: plain git acts on this setting"
        marker.unlink()
        prov.git_merged(str(repo), "main")
        prov.pushed_worktree_head(str(repo), _git(repo, "rev-parse", "HEAD"), None)
        assert not marker.exists()
    finally:
        server.shutdown()
        server.server_close()


# -- objects only the remote has ------------------------------------------------------


def _partial(home: Path, repo: Path, marker: Path) -> None:
    """The unpushed commit's old file content exists only on the remote."""
    blob = _git(repo, "rev-parse", "HEAD~1:f.txt")
    (repo / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    _config(
        repo,
        core__repositoryformatversion="1",
        extensions__partialClone="origin",
        remote__origin__promisor="true",
        remote__origin__uploadpack=_script(home, marker, "p", 'exec git-upload-pack "$@"'),
    )


def test_push_check_does_not_download_and_does_not_pass_unread(
    home: Path, repo: Path, marker: Path
) -> None:
    _partial(home, repo, marker)
    refused = check_git_secret_leak("git push origin main", cwd=str(repo))
    assert not marker.exists()
    assert refused is not None
    assert "could not be checked for credentials" in refused[0]
    assert "Nothing was run" in refused[0]

    # The advice in the refusal works: reading once brings the objects here.
    assert "git log -p HEAD --not --remotes" in refused[0]
    _git(repo, "log", "-p", "HEAD", "--not", "--remotes")
    assert marker.exists(), "control: plain git downloads here"
    marker.unlink()
    assert check_git_secret_leak("git push origin main", cwd=str(repo)) is None
    assert not marker.exists()


def test_state_checks_do_not_download(home: Path, repo: Path, marker: Path) -> None:
    _partial(home, repo, marker)
    elsewhere = "1" * 40
    _git(repo, "cat-file", "-e", elsewhere, check=False)
    assert marker.exists(), "control: plain git downloads here"
    marker.unlink()
    assert not prov._has_commit(str(repo), elsewhere)
    assert not marker.exists()
    # Too old for GIT_NO_LAZY_FETCH: no transport is allowed either.
    argv, env = git_launcher.prepare(["-C", str(repo), "cat-file", "-e", elsewhere])
    env.pop("GIT_NO_LAZY_FETCH")
    assert subprocess.run(argv, env=env, capture_output=True, timeout=60).returncode != 0
    assert not marker.exists()


def test_partial_clone_with_its_objects_is_scanned_as_before(
    home: Path, repo: Path, marker: Path
) -> None:
    _config(repo, remote__origin__promisor="true")
    assert check_git_secret_leak("git push origin main", cwd=str(repo)) is None
    (repo / "train.py").write_text(SECRET)
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-qm", "train")
    refused = check_git_secret_leak("git push origin main", cwd=str(repo))
    assert refused is not None and "train.py:1" in refused[0]


# -- bare repositories ----------------------------------------------------------------


def _lay_out_bare(home: Path, repo: Path, marker: Path) -> Path:
    """The repository's parts directly in a folder that is also its work tree."""
    folder = home / "folder"
    shutil.move(str(repo / ".git"), folder)
    shutil.copy(repo / "f.txt", folder / "f.txt")
    settings = ("config", "--file", str(folder / "config"))
    _git(home, *settings, "core.bare", "false")
    _git(home, *settings, "core.worktree", str(folder))
    _git(home, *settings, "core.fsmonitor", _script(home, marker, "p"))
    return folder


@pytest.mark.parametrize(
    "command", ["git commit -m x", "git commit -am x", "git add . && git commit -m x", "git push"]
)
def test_unnamed_bare_repository_is_not_read_and_not_passed(
    home: Path, repo: Path, marker: Path, command: str
) -> None:
    folder = _lay_out_bare(home, repo, marker)
    explicit = ("-c", "safe.bareRepository=explicit", "-C", str(folder))
    if _git(home, *explicit, "rev-parse", "--git-dir", check=False):
        pytest.skip("this git does not tell named and unnamed bare repositories apart")
    _git(folder, "status", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    refused = check_git_secret_leak(f"cd {folder} && {command}", cwd=str(home))
    assert not marker.exists()
    assert refused is not None
    assert "laid out as a bare repository" in refused[0] and "--git-dir" in refused[0]


def test_named_bare_repository_is_scanned_as_before(home: Path, repo: Path) -> None:
    bare = home / "mirror.git"
    _git(home, "clone", "-q", "--bare", str(repo), "mirror.git")
    named = f"git --git-dir={bare} push origin main"
    assert check_git_secret_leak(named, cwd=str(home)) is None

    _git(repo, "checkout", "-qf", "main")
    (repo / "train.py").write_text(SECRET)
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-qm", "train")
    _git(repo, "push", "-q", str(bare), "main")
    refused = check_git_secret_leak(named, cwd=str(home))
    assert refused is not None and "train.py:1" in refused[0]


def test_worktrees_and_submodules_are_scanned_as_before(home: Path, repo: Path) -> None:
    bare = home / "mirror.git"
    _git(home, "clone", "-q", "--bare", str(repo), "mirror.git")
    _git(bare, "worktree", "add", "-q", "-b", "side", str(home / "tree"))
    _git(repo, "checkout", "-qf", "main")
    source = home / "source"
    _git(home, "clone", "-q", str(home / "origin.git"), "source")
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(source), "sub")
    assert (repo / "sub" / ".git").is_file()

    for tree in (home / "tree", repo / "sub"):
        assert check_git_secret_leak("git commit -am x", cwd=str(tree)) is None
        (tree / "f.txt").write_text(SECRET)
        refused = check_git_secret_leak("git commit -am x", cwd=str(tree))
        assert refused is not None and "f.txt:1" in refused[0], tree


def test_local_bare_origin_still_counts_as_a_repository(home: Path, repo: Path) -> None:
    origin = str(home / "origin.git")
    assert prov._is_bare_repository(origin)
    assert not prov._is_bare_repository(str(repo))
    assert prov._is_repo_at(origin) and prov._is_repo_at(str(repo))
    assert not prov._is_repo_at(str(home))
    _git(repo, "tag", "v1")
    _git(repo, "push", "-q", "origin", "v1")
    assert set(prov._tag_commits(origin) or {}) == {"v1"}


# -- what must keep working -------------------------------------------------------------


def _stat_dirty_with_filter(repo: Path) -> None:
    """``g.txt`` differs from its blob until ``filter.<name>.clean`` has run."""
    _git(repo, "checkout", "-qf", "main")
    (repo / "g.txt").write_text("ONE\n")


def test_users_own_filter_still_counts(home: Path, repo: Path) -> None:
    _attributes(repo, "g.txt filter=lower")
    _stat_dirty_with_filter(repo)
    assert prov.worktree_changes(str(repo)) == [" M g.txt"]
    _git(home, "config", "--global", "filter.lower.clean", "tr A-Z a-z")
    assert prov.worktree_changes(str(repo)) == []

    # Repeated by the repository with another program: the user's one is used.
    _config(repo, filter__lower__clean="cat")
    assert prov.worktree_changes(str(repo)) == []


def test_git_lfs_installed_for_one_repository_still_counts(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _script(home, home / "lfs-ran", "git-lfs", "tr A-Z a-z")
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    _attributes(repo, "g.txt filter=lfs")
    _stat_dirty_with_filter(repo)
    _config(repo, filter__lfs__clean="git-lfs clean -- %f")
    assert prov.worktree_changes(str(repo)) == []
    assert (home / "lfs-ran").exists()

    # ... unless the repository also tells git-lfs to run something.
    (home / "lfs-ran").unlink()
    _git(repo, "config", "lfs.extension.x.clean", _script(home, marker, "p", "cat"))
    assert prov.worktree_changes(str(repo)) == [" M g.txt"]
    assert not (home / "lfs-ran").exists() and not marker.exists()


def test_inner_changes_still_make_a_checkout_dirty(repo: Path) -> None:
    _git(repo, "checkout", "-qf", "main")
    inner = _submodule(repo)
    assert prov.worktree_changes(str(repo)) == [" M inner"]
    _git(inner, "checkout", "-qf", "main")
    assert prov.worktree_changes(str(repo)) == []


@pytest.mark.parametrize("setup", [_case_clean, _case_included, _case_worktree_scope])
def test_older_git_without_scopes_keeps_working(
    home: Path,
    repo: Path,
    marker: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: Setup,
) -> None:
    """git before 2.26 rejects ``--show-scope`` with a usage error."""
    setup(home, repo, marker)
    real = shutil.which("git")
    (home / "git").write_text(
        f'#!/bin/sh\ncase " $* " in *" --show-scope "*) exit 129;; esac\nexec "{real}" "$@"\n'
    )
    (home / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    assert prov.worktree_changes(str(repo)) == [" M f.txt"]
    assert not marker.exists()


def test_driver_name_containing_equals_is_switched_off(
    home: Path, repo: Path, marker: Path
) -> None:
    """``-c`` cannot name a driver with ``=`` in it; the environment can."""
    _attributes(repo, "* filter=a=b")
    _git(repo, "config", "filter.a=b.clean", _script(home, marker, "p", "cat"))
    _git(repo, "status", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    argv, env = git_launcher.prepare(["-C", str(repo), "status"])
    assert env["GIT_CONFIG_COUNT"] == "2"
    assert env["GIT_CONFIG_KEY_0"] == "filter.a=b.clean"
    assert env["GIT_CONFIG_VALUE_0"] == ""
    assert env["GIT_CONFIG_KEY_1"] == "filter.a=b.required"
    assert env["GIT_CONFIG_VALUE_1"] == "false"
    assert prov.worktree_changes(str(repo)) == [" M f.txt"]
    assert not marker.exists()


def test_driver_name_with_equals_on_old_git_means_unknown(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git too old for ``GIT_CONFIG_COUNT`` leaves that driver on: refuse to read."""
    _attributes(repo, "* filter=a=b")
    _git(repo, "config", "filter.a=b.clean", _script(home, marker, "p", "cat"))
    _old_git_wrapper(home, monkeypatch)
    with pytest.raises(git_launcher.GitUnreadable):
        git_launcher.prepare(["-C", str(repo), "status"])
    assert prov.worktree_changes(str(repo)) is None
    assert prov.clone_state(str(repo)) == "unknown"
    assert not marker.exists()


def _old_git_wrapper(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = shutil.which("git")
    wrapper = home / "git"
    wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "git version 2.30.0"; exit 0; fi\n'
        f'exec "{real}" "$@"\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")


@pytest.mark.parametrize("command", ["git commit -am x", "git add . && git commit -m x"])
def test_secret_check_scans_a_repository_whose_driver_name_contains_equals(
    home: Path, repo: Path, marker: Path, command: str
) -> None:
    """The driver is switched off, so the secret in the working tree is found."""
    (repo / "f.txt").write_text(SECRET)
    _attributes(repo, "* filter=a=b")
    _git(repo, "config", "filter.a=b.clean", _script(home, marker, "p", "cat"))
    refused = check_git_secret_leak(command, cwd=str(repo))
    assert refused is not None and "f.txt" in refused[0]
    assert not marker.exists()


@pytest.mark.parametrize("command", ["git commit -am x", "git add . && git commit -m x"])
def test_secret_check_refuses_when_a_driver_cannot_be_switched_off(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """GitUnreadable from the launcher is a refusal, never an unscanned pass."""
    (repo / "f.txt").write_text(SECRET)
    _attributes(repo, "* filter=a=b")
    _git(repo, "config", "filter.a=b.clean", _script(home, marker, "p", "cat"))
    _old_git_wrapper(home, monkeypatch)
    refused = check_git_secret_leak(command, cwd=str(repo))
    assert refused is not None
    assert "could not be checked for credentials" in refused[0]
    assert "cannot switch off" in refused[0]
    assert not marker.exists()


def test_secret_check_reports_a_settings_read_timeout_as_a_busy_hold(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out settings read must not fault a setting that does not exist."""

    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(git_launcher.subprocess, "run", timeout)
    refused = check_git_secret_leak("git add . && git commit -m x", cwd=str(repo))
    assert refused is not None
    assert "timed out" in refused[0] and "(busy hold)" in refused[0]
    assert "remove the repository setting" not in refused[0]


@pytest.mark.asyncio
async def test_checkpoint_keeps_the_busy_hold_on_a_settings_read_timeout(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checkpoint returns the busy-hold text for a timed-out settings read."""
    from local_operator.guardrails.check import (
        CallContext,
        GuardSettings,
        check_tool_call,
    )

    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(git_launcher.subprocess, "run", timeout)
    ctx = CallContext(
        cwd=str(repo),
        env={"HOME": str(repo.parent)},
        scratchpad=str(tmp_path / "scratchpad"),
        session_id="test-session",
    )
    outcome = await check_tool_call(
        "bash",
        {"command": "git add . && git commit -m x"},
        ctx,
        judge=None,
        settings=GuardSettings(rules_dirs=()),
    )
    assert outcome is not None and outcome.blocked
    assert outcome.rule == "pre-push-secret-leak"
    assert "(busy hold)" in outcome.text


def _busy(monkeypatch: pytest.MonkeyPatch, *, lookups: int) -> list[int]:
    """No answer in time to the reads of the changes, nor to the first ``lookups`` lookups.

    A timeout is ``None`` without an exit code in ``failures``. Returns the lookups asked.
    """
    run_git = git_secrets._run_git
    asked: list[int] = []

    def run(args: Sequence[str], **kwargs: Any) -> bytes | None:
        if args[0] in ("diff", "rev-list", "log"):
            return None
        if list(args) == ["rev-parse", "--git-dir"]:
            asked.append(len(asked))
            if len(asked) <= lookups:
                return None
        return run_git(args, **kwargs)

    monkeypatch.setattr(git_secrets, "_run_git", run)
    return asked


@pytest.mark.parametrize("command", ["git commit -m x", "git push"])
def test_a_lookup_that_timed_out_once_does_not_make_the_repository_bare(
    repo: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    asked = _busy(monkeypatch, lookups=1)
    assert check_git_secret_leak(command, cwd=str(repo)) is None
    assert len(asked) == 2


@pytest.mark.parametrize("command", ["git commit -m x", "git push"])
def test_a_lookup_that_keeps_timing_out_is_a_busy_hold(
    repo: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    asked = _busy(monkeypatch, lookups=2)
    refused = check_git_secret_leak(command, cwd=str(repo))
    assert refused is not None
    assert "timed out" in refused[0] and "(busy hold)" in refused[0]
    assert "bare" not in refused[0] and "--git-dir" not in refused[0]
    assert len(asked) == 2


def test_a_bare_layout_is_still_named_when_the_first_lookup_timed_out(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _lay_out_bare(home, repo, marker)
    explicit = ("-c", "safe.bareRepository=explicit", "-C", str(folder))
    if _git(home, *explicit, "rev-parse", "--git-dir", check=False):
        pytest.skip("this git does not tell named and unnamed bare repositories apart")
    _busy(monkeypatch, lookups=1)
    refused = check_git_secret_leak("git commit -m x", cwd=str(folder))
    assert refused is not None
    assert "laid out as a bare repository" in refused[0] and "(busy hold)" not in refused[0]


def test_a_folder_without_a_repository_is_no_busy_hold(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "plain").mkdir()
    _busy(monkeypatch, lookups=2)
    assert check_git_secret_leak("git commit -m x", cwd=str(home / "plain")) is None


def test_inherited_variables_do_not_steer_a_read(
    home: Path, repo: Path, marker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = _script(home, marker, "p")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", program)
    monkeypatch.setenv("GIT_SSH_COMMAND", program)
    monkeypatch.setenv("GIT_ATTR_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.fsmonitor")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", program)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_DIR", str(home / "elsewhere"))
    argv, env = git_launcher.prepare(["-C", str(repo), "rev-parse", "HEAD"])
    assert os.path.isabs(argv[0]) and Path(argv[0]).name == "git"
    # Which of the user's files to read is the user's choice; the rest is ours.
    assert env["GIT_CONFIG_GLOBAL"] == str(home / ".gitconfig")
    assert env["GIT_ATTR_NOSYSTEM"] == "1"
    assert not {"GIT_EXTERNAL_DIFF", "GIT_SSH_COMMAND", "GIT_CONFIG_COUNT", "GIT_DIR"} & set(env)
    assert " M f.txt" in (prov.worktree_changes(str(repo)) or [])
    assert not marker.exists()


def test_secret_check_reads_the_repository_the_command_would_use(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / "train.py").write_text(SECRET)
    _git(repo, "add", "train.py")
    empty = home / "empty"
    empty.mkdir()
    env = {"GIT_DIR": str(repo / ".git"), "GIT_WORK_TREE": str(repo)}
    refused = check_git_secret_leak("git commit -m x", cwd=str(empty), env=env)
    assert refused is not None and "train.py" in refused[0]


# -- the harness's own unasked reads --------------------------------------------------


@pytest.mark.parametrize("setup", STATUS_CASES, ids=_numbered(STATUS_CASES))
def test_unasked_reads_outside_guard_only_read(
    home: Path, repo: Path, marker: Path, setup: Setup
) -> None:
    setup(home, repo, marker)
    _git(repo, "status", check=False)
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()

    status = ("status", "--porcelain", "-z")
    assert " M f.txt" in (artifact_integrity._run_git_text(repo, status, timeout_s=20) or "")
    stat = artifact_ledger._run_git(repo, ("diff", "--stat", "HEAD"), timeout_s=20)
    assert "f.txt" in (stat or "")
    assert delegated_retention._repo_has_unsaved_work(str(repo))
    assert builtin._is_git_ignored(repo, repo / "f.txt", timeout_s=20) is False
    assert not marker.exists()


def test_removing_a_worktree_reads_that_worktrees_settings(
    home: Path, repo: Path, marker: Path
) -> None:
    tree = home / "tree"
    _git(repo, "worktree", "add", "-q", "-b", "side", str(tree), "origin/main")
    _case_worktree_scope(home, tree, marker)
    os.utime(tree / "g.txt", (1, 1))
    _git(tree, "status")
    assert marker.exists(), "control: plain git acts on this setting"
    marker.unlink()
    assert delegated_retention._remove_linked_worktree(repo, tree) is None
    assert not tree.exists() and not marker.exists()


# -- one way to start git ----------------------------------------------------------------

_STARTERS = {
    "run",
    "Popen",
    "call",
    "check_call",
    "check_output",
    "getoutput",
    "getstatusoutput",
    "system",
    "popen",
    "create_subprocess_exec",
    "create_subprocess_shell",
}
#: The other programs Guard starts. Extend it only for a program that is not git.
_OTHER_PROGRAMS = {"gh", "glab", "lsof", "ps"}


def _prepared(function: ast.AST) -> set[str]:
    """Names this function unpacked from ``git_launcher.prepare``."""
    return {
        target.elts[0].id
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "git_launcher.prepare"
        for target in node.targets
        if isinstance(target, ast.Tuple) and isinstance(target.elts[0], ast.Name)
    }


def _imported_names(tree: ast.AST) -> tuple[dict[str, str], dict[str, tuple[str, str]], list[int]]:
    """Module aliases, function aliases, and lines that alias git_launcher itself."""
    modules: dict[str, str] = {}
    functions: dict[str, tuple[str, str]] = {}
    aliased: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                bound = alias.asname or name.split(".")[0]
                if alias.asname is not None and (
                    name == "local_operator.guardrails.git_launcher"
                    or name.endswith(".guardrails.git_launcher")
                ):
                    aliased.append(node.lineno)
                if name in ("os", "subprocess", "asyncio"):
                    modules[bound] = name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                bound = alias.asname or alias.name
                if module == "local_operator.guardrails" and alias.name == "git_launcher":
                    if alias.asname is not None:
                        aliased.append(node.lineno)
                elif module.endswith("guardrails.git_launcher"):
                    aliased.append(node.lineno)
                if module in ("os", "subprocess", "asyncio"):
                    functions[bound] = (module, alias.name)
    return modules, functions, aliased


def _is_other_program(first: ast.expr) -> bool:
    if isinstance(first, ast.Call) and ast.unparse(first.func) == "_forge_cli" and first.args:
        first = first.args[0]
    return isinstance(first, ast.Constant) and first.value in _OTHER_PROGRAMS


def _call_target(
    func: ast.expr, modules: dict[str, str], functions: dict[str, tuple[str, str]]
) -> tuple[str, str]:
    """The module and function name a call names, through import aliases."""
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return modules.get(func.value.id, func.value.id), func.attr
    if isinstance(func, ast.Name) and func.id in functions:
        return functions[func.id]
    module, _, name = ast.unparse(func).rpartition(".")
    return module, name


def _unlaunched(source: str) -> list[int]:
    """Lines that start a program which is neither known nor prepared by the launcher."""
    tree = ast.parse(source)
    modules, functions, aliased = _imported_names(tree)
    allowed: set[ast.expr] = set()
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = _prepared(function)
            allowed |= {
                node.args[0]
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in names
            }
    lines = list(aliased)
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            first = node.elts[0]
            second = node.elts[1] if len(node.elts) > 1 else None
            names_programs = isinstance(second, ast.Constant) and second.value == "git.exe"
            if isinstance(first, ast.Constant) and first.value == "git" and not names_programs:
                lines.append(node.lineno)
        if not isinstance(node, ast.Call):
            continue
        module, function_name = _call_target(node.func, modules, functions)
        starts = (module in ("subprocess", "asyncio", "sp") and function_name in _STARTERS) or (
            module == "os"
            and (
                function_name in _STARTERS
                or function_name.startswith(("exec", "spawn", "posix_spawn"))
            )
        )
        if not starts:
            continue
        program = node.args[0] if node.args else None
        if program in allowed:
            continue
        if isinstance(program, ast.List) and program.elts and _is_other_program(program.elts[0]):
            continue
        lines.append(node.lineno)
    return sorted(set(lines))


@pytest.mark.parametrize(
    "path",
    [p for p in sorted(GUARDRAILS.glob("*.py")) if p.name != "git_launcher.py"],
    ids=lambda p: p.stem,
)
def test_guard_modules_start_git_only_through_the_launcher(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    assert _unlaunched(source) == [], f"{path.name}: use git_launcher.run or git_launcher.prepare"
    assert "from subprocess import" not in source, f"{path.name}: import the module instead"


@pytest.mark.parametrize(
    "line",
    [
        'subprocess.run(["git", "status"])',
        'argv = ["git", "status"]\nsubprocess.Popen(argv)',
        "subprocess.run(argv)",
        'subprocess.run("git status", shell=True)',
        'os.system("git status")',
        'os.execvp("git", ["git", "status"])',
        'asyncio.create_subprocess_exec("git", "status")',
        'from os import system\nsystem("git status")',
        'from os import system as run_cmd\nrun_cmd("git status")',
        'import os as operating\noperating.system("git status")',
        'import subprocess as p\np.run(["git", "status"])',
        'from subprocess import run as r\nr(["git", "status"])',
        'from local_operator.guardrails import git_launcher as gl\ngl.run(["status"])',
        'import local_operator.guardrails.git_launcher as gl\ngl.run(["status"])',
    ],
)
def test_the_check_above_notices_other_ways(line: str) -> None:
    assert _unlaunched(line)
