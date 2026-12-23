"""The one way Guard starts git.

WHY THIS EXISTS
---------------
Guard reads repositories to rate a command BEFORE anyone approves it, in folders
the command names. Git is configurable by the repository it reads, so a plain read
is only a read if the repository's own settings are treated as data. Every git
process Guard starts is therefore built here: :func:`prepare` turns git arguments
into an argv and an environment in which the repository's settings can neither
start a program nor reach the network. ``test_git_launcher.py`` fails when a
guardrails module starts git any other way.

HOW IT DECIDES
--------------
- **Fixed settings** (:data:`_SETTINGS`, :func:`_environment`) go on every call.
  ``-c`` outranks every configuration file and git hands it on to the git
  processes it starts itself (one per submodule for ``status``). A git too old to
  know a setting ignores it.
- **Named drivers** cannot be switched off by a fixed setting because the
  repository picks the name. Commands that may use one (:func:`_uses_drivers`) are
  preceded by one ``git config`` read, and each name found gets its own ``-c``.
- **The user's own configuration still counts** (system and global files): git-lfs
  installed for the user keeps cleaning files, so a stat-dirty LFS file still
  compares equal. Only what the REPOSITORY adds or changes is dropped.
- **Failing closed:** a repository whose settings cannot be read or overridden
  raises :class:`GitUnreadable`. It is an ``OSError`` so that callers, which all
  read "git did not start" as "unknown", need no second path.
- **Which git:** the first one in ``PATH``'s absolute folders, started by its full
  path (:func:`_git_program`), never one lying in the folder being read.
"""

from __future__ import annotations

import errno
import functools
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from local_operator import procstate
from local_operator.guardrails import hostpath
from local_operator.guardrails.hostpath import os


class GitUnreadable(OSError):
    """This repository's settings could not be read or neutralised."""


#: On every call. Each is documented in git-config(1).
_SETTINGS = (
    # Empty, not ``false``: git before 2.36 takes ``false`` for a program name,
    # while empty means "none" to both.
    "core.fsmonitor=",
    "core.hooksPath=/dev/null",
    # A folder that merely looks like a bare repository is not one until the
    # caller names it with ``--git-dir``. Unknown (ignored) before git 2.38.
    "safe.bareRepository=explicit",
    "credential.helper=",
    "log.showSignature=false",
    # ``log``/``diff`` start another git, without this call's flags, inside every
    # changed submodule.
    "diff.submodule=short",
    "submodule.recurse=false",
)
#: On calls that may contact a remote: no housekeeping afterwards (it has
#: settings of its own that name programs), and nothing listed for alternates.
_REMOTE_SETTINGS = ("gc.auto=0", "maintenance.auto=false", "core.alternateRefsCommand=true")

#: Flags for which git has no setting, by subcommand.
_PATCH_FLAGS = ("--no-ext-diff", "--no-textconv")
_FLAGS: Mapping[str, tuple[str, ...]] = {
    **dict.fromkeys(("diff", "diff-files", "diff-index", "diff-tree", "log", "show"), _PATCH_FLAGS),
    # The first configured value wins here, so ``-c`` cannot override it.
    "ls-remote": ("--upload-pack=git-upload-pack",),
    "fetch": ("--upload-pack=git-upload-pack", "--no-recurse-submodules"),
}
_REMOTE_COMMANDS = frozenset({"fetch", "ls-remote"})
#: Transports git ships. Any other name is a program picked by a remote's URL.
_TRANSPORTS = "file:git:http:https:ssh"

#: Inherited ``GIT_*`` variables that only choose WHICH of the user's own
#: configuration files git reads. Every other one is dropped.
_CONFIG_FILE_VARS = (
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_NOSYSTEM",
    "GIT_ATTR_NOSYSTEM",
)
#: Which repository a command is about. Kept only where the caller asks, i.e.
#: where the command under review would inherit them too.
_LOCATION_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)

#: Subcommands that only read objects, refs, settings or registrations, so no
#: driver, hook or submodule can take part. Anything not listed is checked.
_NO_DRIVERS = frozenset(
    {
        "cat-file",
        "check-ignore",
        "config",
        "diff-tree",
        "for-each-ref",
        "log",
        "merge-base",
        # Its caller declines when any merge driver is configured.
        "merge-tree",
        "remote",
        "rev-list",
        "rev-parse",
        "show",
        "show-ref",
        "symbolic-ref",
        "version",
    }
)
_GLOBAL_OPTIONS_WITH_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace"})

_DRIVER_KEYS = (
    r"^(filter\..*\.(clean|smudge|process|required)|hook\..*\.command"
    r"|lfs\.extension\..*|core\.sshcommand)$"
)
_FILTER_FIELDS = ("clean", "smudge", "process")
#: What ``git lfs install --local`` writes: the user's installed git-lfs, not a
#: program the repository chose.
_LFS_COMMANDS = frozenset(
    {
        "git-lfs clean -- %f",
        "git-lfs smudge -- %f",
        "git-lfs smudge --skip -- %f",
        "git-lfs filter-process",
        "git-lfs filter-process --skip",
    }
)
_DEFAULT_SSH = "ssh -o BatchMode=yes"

#: Longest one settings read may take; a caller with a shorter budget passes it.
_SETTINGS_TIMEOUT_S = 10.0


def askpass_false() -> str:
    """An absolute ``false`` for ``GIT_ASKPASS``, resolved where it actually lives.

    WHY (QA round 2, PR #4098): ``/bin/false`` does not exist on macOS (it is
    ``/usr/bin/false``), so git failed to spawn the askpass at all. That still
    failed closed, but by accident. Looked up only in the system directories,
    never ``$PATH``, so nothing on the caller's path can stand in for it; the
    last resort is an empty string, which git treats as "no askpass" (and
    ``GIT_TERMINAL_PROMPT=0`` plus no tty still refuses any prompt).
    """
    return shutil.which("false", path="/usr/bin:/bin") or ""


@functools.lru_cache(maxsize=8)
def _git_programs(path: str) -> tuple[str, ...]:
    """Every git in ``path``'s absolute folders, in order.

    Same rule as :func:`local_operator.procstate.program_on_path`: Windows, and
    ``shutil.which`` there, look for a bare name in the current folder before ``PATH``,
    so each folder is asked by name and relative entries are skipped. Kept separate
    because the ``PATH`` is the caller's here, and one match is not enough.
    """
    folders = (folder.strip('"') for folder in path.split(os.pathsep))
    found = (
        shutil.which(hostpath.native(os.path.join(f, "git"))) for f in folders if os.path.isabs(f)
    )
    return tuple(dict.fromkeys(program for program in found if program))


def _git_program(env: Mapping[str, str], reading: Sequence[str]) -> str:
    """The full path of the git to start for a read in the folders ``reading``.

    The search is cached per ``PATH`` value. Nothing cached is trusted: the program
    must still be there, and is weighed against this call's folders every time.
    """
    avoid = {os.path.normcase(os.path.realpath(folder)) for folder in reading}
    if "PATH" not in env:
        # No PATH in the caller's environment: use the one this process runs with.
        fallback = procstate.program_on_path("git")
        if fallback is not None:
            folder = os.path.normcase(os.path.realpath(os.path.dirname(fallback)))
            if folder not in avoid:
                return fallback
        raise GitUnreadable(errno.ENOENT, "no git on PATH")
    path = env["PATH"]
    for _ in range(2):
        for program in _git_programs(path):
            folder = os.path.normcase(os.path.realpath(os.path.dirname(program)))
            if folder not in avoid and os.access(program, os.X_OK):
                return program
        _git_programs.cache_clear()  # moved by an upgrade, or installed since
    raise GitUnreadable(errno.ENOENT, "no git on PATH")


def _directory(options: Sequence[str], cwd: str | None) -> str:
    """Where git ends up for ``-C`` options given in ``cwd``."""
    where = cwd or "."
    for option, value in zip(options, options[1:], strict=False):
        if option == "-C":
            where = os.path.join(where, value)
    return where


def _environment(
    base: Mapping[str, str] | None, *, remote: bool, keep_location: bool
) -> dict[str, str]:
    source = os.environ if base is None else base
    kept = _CONFIG_FILE_VARS + (_LOCATION_VARS if keep_location else ())
    env = {
        key: value
        for key, value in source.items()
        if key != "SSH_ASKPASS" and (not key.startswith("GIT_") or key in kept)
    }
    env.update(
        # No prompt of any kind, and no index refresh written as a side effect.
        GIT_TERMINAL_PROMPT="0",
        GIT_ASKPASS=askpass_false(),
        GIT_OPTIONAL_LOCKS="0",
        GIT_PAGER="cat",
        # A partial clone fetches what it lacks in the middle of a read: ~30 s
        # per object against ~/local-operator-ui (2026-11-25), where a remnant
        # with 1,164 foreign blobs ran into the timeout. An object only the
        # remote holds is not "already in Git here", so missing is also the
        # fail-closed answer. The empty transport list says the same to a git
        # too old for the variable.
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL=_TRANSPORTS if remote else "",
        # Set but empty: ``core.gitProxy`` is not consulted.
        GIT_PROXY_COMMAND="",
    )
    return env


def _split(args: Sequence[str]) -> tuple[list[str], str, list[str]]:
    """``(global options, subcommand, the rest)``."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in _GLOBAL_OPTIONS_WITH_VALUE else 1
    if i >= len(args):
        raise GitUnreadable("no git subcommand")
    return list(args[:i]), args[i], list(args[i + 1 :])


def _uses_drivers(subcommand: str, rest: Sequence[str]) -> bool:
    """Can this command run a filter, a named hook or a transport program?"""
    if subcommand in ("diff", "diff-index"):
        return "--cached" not in rest
    if subcommand == "ls-files":
        return "-m" in rest or "--modified" in rest
    if subcommand == "hash-object":
        return "--no-filters" not in rest
    if subcommand == "worktree":
        # Only an unforced ``remove`` compares files first.
        return rest[:1] == ["remove"] and not {"-f", "--force"} & {*rest}
    return subcommand not in _NO_DRIVERS


def _enters_submodules(subcommand: str, rest: Sequence[str]) -> bool:
    """Does git start another git in each populated submodule for this command?"""
    if subcommand not in ("status", "diff", "diff-files", "diff-index", "worktree"):
        return False
    return not {"--ignore-submodules", "--ignore-submodules=all", "--ignore-submodules=dirty"} & {
        *rest
    }


def _settings_args(settings: Sequence[str]) -> list[str]:
    return [part for setting in settings for part in ("-c", setting)]


def _native_options(options: Sequence[str]) -> list[str]:
    """Global options with path values in the host's spelling for ``git``."""
    out: list[str] = []
    index = 0
    while index < len(options):
        item = options[index]
        if item in ("-C", "--git-dir", "--work-tree") and index + 1 < len(options):
            out += [item, hostpath.native(options[index + 1])]
            index += 2
        elif item.startswith(("--git-dir=", "--work-tree=")):
            name, _, value = item.partition("=")
            out.append(f"{name}={hostpath.native(value)}")
            index += 1
        else:
            out.append(item)
            index += 1
    return out


class _Repository(NamedTuple):
    """Where a settings read runs: the same place as the command it precedes."""

    program: str
    options: Sequence[str]
    cwd: str | None
    env: Mapping[str, str]
    timeout: float

    def read(self, *args: str) -> tuple[int, str]:
        try:
            done = subprocess.run(
                [
                    self.program,
                    *_settings_args(_SETTINGS),
                    *_native_options(self.options),
                    *args,
                ],
                cwd=None if self.cwd is None else hostpath.native(self.cwd),
                env=dict(self.env),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitUnreadable("reading the repository's settings timed out") from exc
        except subprocess.SubprocessError as exc:
            raise GitUnreadable("reading the repository's settings failed") from exc
        return done.returncode, done.stdout.decode("utf-8", "surrogateescape")

    def drivers(self) -> list[tuple[bool, str, str]]:
        """``(set by the user's own files, key, value)`` for every driver setting."""
        query = ("--null", "--get-regexp", _DRIVER_KEYS)
        code, out = self.read("config", "--show-scope", *query)
        if code in (0, 1):
            fields = out.split("\0")[:-1]
            rows = list(zip(fields[::2], fields[1::2], strict=True))
        else:
            # git before 2.26 cannot say where a value came from: read the
            # repository's own files, whose values are the ones to drop.
            rows = []
            for scope in ("--local", "--worktree"):
                code, out = self.read("config", scope, "--includes", *query)
                if code in (0, 1):
                    rows += [("local", field) for field in out.split("\0")[:-1]]
                elif scope == "--local" and self.read("rev-parse", "--git-dir")[0] == 0:
                    raise GitUnreadable("the repository's settings are not readable")
        found = []
        for scope, field in rows:
            key, _, value = field.partition("\n")
            found.append((scope in ("system", "global"), key, value))
        return found

    def submodules(self) -> list[_Repository]:
        """The populated submodules, each to be read as a repository of its own."""
        code, out = self.read("ls-files", "--stage", "-z", "--", ":/")
        if code != 0:
            return []  # no repository or no index here: the command itself will say so
        base = _directory(self.options, self.cwd)
        env = {k: v for k, v in self.env.items() if k not in _LOCATION_VARS}
        entries = (row.partition("\t") for row in out.split("\0") if row.startswith("160000 "))
        paths = dict.fromkeys(os.path.join(base, path) for _, _, path in entries)
        return [
            self._replace(options=("-C", path), cwd=None, env=env)
            for path in paths
            if os.path.lexists(os.path.join(path, ".git"))
        ]


def _overrides(found: Sequence[tuple[bool, str, str]]) -> list[tuple[str, str]]:
    """The ``(key, value)`` settings that drop what the repository added."""
    users: dict[str, str] = {}
    theirs: dict[str, str] = {}
    out: dict[str, str] = {}
    for trusted, key, value in found:
        if key.startswith("hook."):
            # No hook belongs in a read, whoever configured it.
            out[key.removesuffix(".command") + ".enabled"] = "false"
        else:
            (users if trusted else theirs)[key] = value
    # The user's git-lfs would run these on the repository's behalf.
    lfs_extended = any(key.startswith("lfs.extension.") for key in theirs)
    drivers = {key.rpartition(".")[0] for key in theirs if key.startswith("filter.")}
    if lfs_extended:
        drivers.add("filter.lfs")
    for driver in drivers:
        for field in _FILTER_FIELDS:
            key = f"{driver}.{field}"
            if driver == "filter.lfs" and lfs_extended:
                out[key] = ""
            elif key in theirs and not (driver == "filter.lfs" and theirs[key] in _LFS_COMMANDS):
                out[key] = users.get(key, "")
        if any(key.startswith(f"{driver}.") for key in out):
            # A driver that is off must pass files through, not fail the read.
            out[f"{driver}.required"] = "false"
    if "core.sshcommand" in theirs:
        out["core.sshcommand"] = users.get("core.sshcommand", _DEFAULT_SSH)
    return list(out.items())


#: ``GIT_CONFIG_COUNT``/``KEY``/``VALUE`` first appear in this git version.
_CONFIG_ENV_MIN = (2, 31)


@functools.lru_cache(maxsize=16)
def _config_env_supported(program: str, stamp: tuple[int, int] | None) -> bool:
    """Does this git understand ``GIT_CONFIG_COUNT`` (and pairs)?"""
    del stamp  # only part of the cache key, so a replaced program is asked again
    try:
        done = subprocess.run(
            [program, "--version"], capture_output=True, text=True, timeout=2, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    words = done.stdout.split()
    if done.returncode != 0 or len(words) < 3 or words[:2] != ["git", "version"]:
        return False
    parts = words[2].split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= _CONFIG_ENV_MIN
    except (IndexError, ValueError):
        return False


def _supports_config_env(program: str) -> bool:
    try:
        info = os.stat(program)
    except OSError:
        stamp = None
    else:
        stamp = (info.st_mtime_ns, info.st_size)
    return _config_env_supported(program, stamp)


def _driver_settings(repository: _Repository, *, submodules: bool) -> list[tuple[str, str]]:
    found = repository.drivers()
    # Git reads each submodule with ITS settings, and only ``-c`` reaches there.
    pending = repository.submodules() if submodules else []
    seen: set[str] = set()
    while pending:
        inner = pending.pop()
        real = os.path.realpath(inner.options[1])
        if real not in seen:
            seen.add(real)
            found += inner.drivers()
            pending += inner.submodules()
    return _overrides(found)


def prepare(
    args: Sequence[str],
    *,
    cwd: str | None = None,
    base: Mapping[str, str] | None = None,
    keep_location: bool = False,
    timeout: float = _SETTINGS_TIMEOUT_S,
) -> tuple[list[str], dict[str, str]]:
    """``(argv, environment)`` that run ``git <args>`` as a pure read.

    ``cwd`` is the directory the caller will start it in, ``base`` the environment
    to derive from (default: this process's). ``keep_location`` keeps ``GIT_DIR``
    and its siblings from ``base`` for a caller that reads the repository the
    command under review would use.

    May start git itself to read settings, each time for ``timeout`` at most.
    Raises :class:`GitUnreadable` when that gives no answer, so call it where a
    failed start is already handled.
    """
    options, subcommand, rest = _split(args)
    remote = subcommand in _REMOTE_COMMANDS
    env = _environment(base, remote=remote, keep_location=keep_location)
    program = _git_program(env, [".", _directory(options, cwd)])
    settings = [*_SETTINGS, *(_REMOTE_SETTINGS if remote else ())]
    env_settings: list[tuple[str, str]] = []
    if _uses_drivers(subcommand, rest):
        # ``worktree remove`` compares the files of the tree it names.
        named = ["-C", rest[-1]] if subcommand == "worktree" else []
        for key, value in _driver_settings(
            _Repository(program, [*options, *named], cwd, env, timeout),
            submodules=_enters_submodules(subcommand, rest),
        ):
            # ``-c`` ends the key at its first ``=``, so a driver name containing one
            # goes through the environment's equivalent instead. A git too old for
            # that leaves the driver on, so it has to be refused.
            if "=" in key:
                env_settings.append((key, value))
            else:
                settings.append(f"{key}={value}")
    if env_settings:
        if not _supports_config_env(program):
            raise GitUnreadable("a driver name git cannot override")
        env = dict(env)
        env["GIT_CONFIG_COUNT"] = str(len(env_settings))
        for index, (key, value) in enumerate(env_settings):
            env[f"GIT_CONFIG_KEY_{index}"] = key
            env[f"GIT_CONFIG_VALUE_{index}"] = value
    # The caller's own ``-c`` come after ours and therefore still win.
    argv = [program, *_settings_args(settings), *_native_options(options), subcommand]
    return [*argv, *_FLAGS.get(subcommand, ()), *rest], env


def run(
    args: Sequence[str],
    *,
    cwd: str | None = None,
    base: Mapping[str, str] | None = None,
    timeout: float = _SETTINGS_TIMEOUT_S,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run`` for ``git <args>``, through :func:`prepare`."""
    argv, env = prepare(args, cwd=cwd, base=base, timeout=timeout)
    run_cwd = None if cwd is None else hostpath.native(cwd)
    return subprocess.run(argv, cwd=run_cwd, env=env, timeout=timeout, **kwargs)
