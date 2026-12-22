"""Whether git, started in a folder, would stay on this machine.

:func:`hostpath.reach` refuses a path that leads to a network share this session
does not live on. That is not enough for a git process: git goes on to every place
the repository itself names, so :func:`git_reach` follows the same names first and
refuses the repository if one of them leaves. Nothing here starts git or decides
which settings it runs with.

On a POSIX host a path never opens a share, and both functions do nothing.
"""

from __future__ import annotations

import errno
import re
from collections import deque
from collections.abc import Iterator, Sequence

from local_operator.guardrails import hostpath
from local_operator.guardrails.hostpath import os

#: Larger than any settings or pointer file git itself writes. Past it the file
#: counts as unreadable, because a cut-off read could hide the rest.
_MAX_BYTES = 1_000_000
#: Entries looked at in a repository whose folder is not a ``.git``.
_MAX_ENTRIES = 20_000
#: Names followed, and files read, for one repository. Whoever wrote its files
#: chooses how many there are, and rating a command must stay quick.
_MAX_LOOKUPS = 4_000
_MAX_FILES = 1_000
#: Entries of a work tree looked at for repositories inside it, nearest first.
_MAX_TREE_ENTRIES = 10_000

_LINE_RE = re.compile(
    # Possessive: a ``[`` that never closes is read once, not once per split of
    # the name. The file belongs to the repository, not to the user.
    r'\s*(?:\[\s*([\w.-]++)(?:[^\]"]|"(?:\\.|[^"\\])*+")*+\])?\s*(?:([A-Za-z][\w-]*)\s*=(.*))?',
    re.S,
)
#: Sections that say where to push and fetch. Only a command that contacts a
#: remote opens those, and the user's own file server is an ordinary remote.
_REMOTE_SECTIONS = frozenset({"remote", "branch", "submodule", "url"})
_REMOTE_COMMANDS = frozenset({"ls-remote", "fetch"})


def _refuse(path: str, why: str) -> hostpath.OffHost:
    return hostpath.OffHost(errno.EACCES, why, hostpath.internal(path))


def _value(raw: str) -> str:
    """A git setting's value: quotes and escapes undone, a comment dropped."""
    out: list[str] = []
    quoted = False
    k = 0
    while k < len(raw):
        c = raw[k]
        if c == "\\" and k + 1 < len(raw):
            k += 1
            out.append(raw[k])
        elif c == '"':
            quoted = not quoted
        elif c in "#;" and not quoted:
            break
        else:
            out.append(c)
        k += 1
    return "".join(out).strip()


def _settings(text: str) -> Iterator[tuple[str, str, str]]:
    """``(section, key, value)`` for every setting in a git configuration file."""
    section = ""
    # A line ending in an odd number of backslashes goes on.
    for line in re.sub(r"(?<!\\)((?:\\\\)*)\\\r?\n", r"\1", text).splitlines():
        found = _LINE_RE.match(line)
        if found is None:
            continue
        section = (found[1] or section).casefold()
        if found[2]:
            yield section, found[2].casefold(), _value(found[3])


def _is_git_dir(folder: str) -> bool:
    """Would git take ``folder`` itself for a repository? Links are not followed."""
    held = [n for n in ("HEAD", "objects", "commondir") if os.path.lexists(os.path.join(folder, n))]
    return "HEAD" in held and len(held) > 1


class _Check:
    """One walk over everything a repository names.

    Each method raises :class:`hostpath.OffHost` where that leads to a share, and
    also where the walk had to stop, since what was not looked at may lead there.
    """

    def __init__(self, *, remotes: bool) -> None:
        self._remotes = remotes
        self._lookups = 0
        self._entries = 0
        self._read: set[str] = set()

    def stay(self, path: str) -> None:
        self._lookups += 1
        if self._lookups > _MAX_LOOKUPS:
            raise _refuse(path, "too many names to check")
        if hostpath.leads_out(path):
            raise _refuse(path, "Guard does not open the network share this leads to")

    def text(self, path: str) -> str:
        """What ``path`` holds the first time it is asked for, else nothing."""
        self.stay(path)
        path = os.path.realpath(path)
        if path in self._read:
            return ""
        try:
            with open(hostpath.reach(path), "rb") as fh:
                data = fh.read(_MAX_BYTES + 1)
        except (OSError, ValueError):
            return ""
        self._read.add(path)
        if len(data) > _MAX_BYTES or len(self._read) > _MAX_FILES:
            raise _refuse(path, "too much to check")
        return data.decode("utf-8", errors="replace")

    def settings(self, path: str, base: str) -> None:
        """Follow every value that could be a path, whatever the setting is called.

        Git has dozens of settings that name a file and gains more. Looking at a
        value that is not a path costs one lookup of a name that does not exist.
        """
        for section, key, value in _settings(self.text(path)):
            if section in _REMOTE_SECTIONS and not self._remotes:
                continue
            value = value.removeprefix(":(optional)")
            if not value or "\x00" in value:
                continue
            include = section in ("include", "includeif") and key == "path"
            folder = os.path.dirname(path) if include else base
            named = os.path.join(folder, os.path.expanduser(hostpath.internal(value)))
            self.stay(named)
            if include:
                self.settings(named, base)

    def objects(self, folder: str) -> None:
        """An object store and the ones it borrows from."""
        self.stay(folder)
        for line in self.text(os.path.join(folder, "info", "alternates")).splitlines():
            if line.strip() and not line.startswith("#"):
                named = hostpath.internal(_value(line) if line.startswith('"') else line)
                self.objects(os.path.join(folder, named))

    def links(self, git_dir: str) -> None:
        """Every link git could follow inside the repository's own folder.

        Git never checks out anything under a name ``.git``, so a folder of that
        name was made here, and its few fixed places are enough. Any other
        repository may be ordinary content of the one around it, and is looked
        through in full.
        """
        made_here = ".git" in git_dir.casefold().split("/")
        pending = [git_dir]
        if made_here:
            fixed = ("objects", "objects/pack", "objects/info", "info", "refs", "worktrees")
            pending += [os.path.join(git_dir, name) for name in fixed]
        while pending:
            folder = pending.pop()
            try:
                with os.scandir(folder) as found:
                    entries = list(found)
            except hostpath.OffHost:
                raise
            except OSError:
                continue
            self._entries += len(entries)
            if self._entries > _MAX_ENTRIES:
                raise _refuse(git_dir, "too many files to check")
            for entry in entries:
                if entry.is_symlink():
                    self.stay(entry.path)
                elif not made_here and entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)

    def repository(self, git_dir: str) -> None:
        self.stay(git_dir)
        common = git_dir
        if shared := self.text(os.path.join(git_dir, "commondir")).strip():
            common = os.path.join(git_dir, hostpath.internal(shared))
            self.stay(common)
        for folder in dict.fromkeys((git_dir, common)):
            self.links(folder)
            for name in ("config", "config.worktree"):
                self.settings(os.path.join(folder, name), folder)
        self.objects(os.path.join(common, "objects"))
        try:
            registered = os.listdir(os.path.join(common, "worktrees"))
        except OSError:
            registered = []
        for name in registered:  # ``git worktree`` looks at each one's folder
            folder = os.path.join(common, "worktrees", name)
            if back := self.text(os.path.join(folder, "gitdir")).strip():
                self.stay(os.path.join(folder, hostpath.internal(back)))

    def below(self, top: str) -> None:
        """The ``.git`` files in the work tree around ``top``.

        A listing of untracked files opens each one to see whether its folder is
        a repository of its own. The nearest folders come first and the number is
        bounded, because an ordinary project can hold any number of files.
        """
        pending = deque([os.path.realpath(top)])
        left = _MAX_TREE_ENTRIES
        while pending and left > 0:
            folder = pending.popleft()
            try:
                with os.scandir(folder) as found:
                    entries = list(found)
            except OSError:
                continue
            left -= len(entries)
            for entry in entries:
                if entry.name.casefold() == ".git":
                    if not entry.is_dir(follow_symlinks=False):
                        self.pointer(entry.path)
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)

    def pointer(self, dotgit: str) -> str:
        """The folder a ``.git`` file names, or an empty string."""
        text = self.text(dotgit)
        if not text.startswith("gitdir:"):
            return ""
        named = hostpath.internal(text[len("gitdir:") :].strip())
        named = os.path.join(os.path.dirname(dotgit), named)
        self.stay(named)
        return named

    def found_from(self, start: str) -> None:
        """The repository git finds from ``start``, looking upwards as git does."""
        self.stay(start)
        folder = os.path.realpath(start)
        if os.path.isfile(folder):  # ``--git-dir`` may name a ``.git`` file
            folder = os.path.dirname(folder)
        while True:
            dotgit = os.path.join(folder, ".git")
            if os.path.lexists(dotgit):
                self.stay(dotgit)
                if not os.path.isdir(dotgit) and (named := self.pointer(dotgit)):
                    return self.repository(named)
                if _is_git_dir(dotgit):
                    return self.repository(dotgit)
            if _is_git_dir(folder):
                return self.repository(folder)
            parent = os.path.dirname(folder)
            if parent == folder or hostpath.is_root(folder):
                return None
            folder = parent


def _subcommand(args: Sequence[str]) -> str:
    """``ls-remote`` of ``-c key=value ls-remote origin``."""
    k = 0
    while k < len(args) and args[k].startswith("-"):
        k += 2 if args[k] == "-c" else 1
    return args[k] if k < len(args) else ""


def git_reach(start: str, args: Sequence[str] = ()) -> str:
    """:func:`hostpath.reach` for the folder ``git args…`` is started in or pointed at.

    Raises :class:`hostpath.OffHost`, an ``OSError`` like any other failed start.
    """
    if hostpath.active():
        command = _subcommand(args)
        check = _Check(remotes=command in _REMOTE_COMMANDS)
        check.found_from(start)
        if command == "status" or "--others" in args:
            check.below(start)
    return hostpath.reach(start)


def leaves_host(start: str, *, untracked: bool = False) -> bool:
    """Would git, started at ``start``, be led to a share Guard does not open?

    ``untracked``: also by the files it would add there.
    """
    if not hostpath.active():
        return False
    try:
        git_reach(start, ("status",) if untracked else ())
    except hostpath.OffHost:
        return True
    except (OSError, ValueError):
        return False
    return False
