"""A Windows host for Guard's tests, on any platform.

``ntpath`` supplies the text rules and a real temporary directory supplies the
files, one subdirectory per drive, so a verdict here comes from the same walk,
listing and ``realpath`` code that runs on Windows. Names are looked up without
regard to case, as NTFS does, even on a case-sensitive volume.

What it cannot stand in for is the real filesystem's own answers (file IDs,
reparse points, 8.3 names); ``test_windows_guard_native.py`` covers those.
"""

from __future__ import annotations

import builtins
import glob
import importlib
import ntpath
import os
import pkgutil
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import guardrails
from local_operator.guardrails import classify, hostpath, provenance

HOME = "C:\\Users\\me"
STATE = HOME + "\\.local-operator"


class _Entry:
    def __init__(self, entry: os.DirEntry[str], parent: str) -> None:
        self._entry = entry
        self.name = entry.name
        self.path = ntpath.join(parent, entry.name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._entry, name)


class _Scan:
    def __init__(self, scan: Any, parent: str) -> None:
        self._scan, self._parent = scan, parent

    def __iter__(self) -> Iterator[_Entry]:
        return (_Entry(entry, self._parent) for entry in self._scan)

    def close(self) -> None:
        self._scan.close()


class FakeWindows:
    """The parts of a Windows ``os`` module Guard's facade calls."""

    name = "nt"
    sep, altsep, pathsep = "\\", "/", ";"

    def __init__(self, root: Path, env: dict[str, str]) -> None:
        self._root = root
        self.environ = env
        self.path = SimpleNamespace(
            **{
                **vars(ntpath),
                "expanduser": lambda p: HOME + p[1:] if p[:2] in ("~", "~\\", "~/") else p,
                "realpath": self._realpath,
                "samefile": lambda a, b: os.path.samefile(self.disk(a), self.disk(b)),
                "isjunction": lambda _p: False,
                **{
                    name: self._on_disk(getattr(os.path, name))
                    for name in ("exists", "lexists", "isdir", "isfile", "islink", "getmtime")
                },
                "ismount": lambda p: ntpath.splitdrive(p)[1] in ("\\", "/"),
            }
        )

    def __getattr__(self, name: str) -> Any:
        if name in ("stat", "lstat", "open", "access", "listdir", "unlink", "mkdir", "makedirs"):
            return self._on_disk(getattr(os, name))
        if name in ("getuid", "O_NOFOLLOW", "O_NONBLOCK", "fchmod", "killpg"):
            raise AttributeError(name)  # not on Windows
        return getattr(os, name)

    def _on_disk(self, call: Any) -> Any:
        return lambda path, *a, **kw: call(self.disk(path), *a, **kw)

    def disk(self, path: Any) -> Any:
        """Where ``path`` really is: ``C:\\x`` is ``<root>/C/x``."""
        if isinstance(path, int):
            return path
        text = os.fspath(path)
        if text.startswith("\\\\?\\"):
            text = text[4:]
        assert "/c/" not in text and not text.startswith("/"), f"Guard's own spelling: {text}"
        drive, rest = ntpath.splitdrive(text)
        if not drive:
            drive, rest = ntpath.splitdrive(ntpath.join(self.getcwd(), text))
        here = self._root / (drive[0].upper() if drive[1:] == ":" else "unc" + drive.strip("\\"))
        for part in ntpath.normpath(rest).strip("\\").split("\\"):
            if part in ("", "."):
                continue
            names = os.listdir(here) if here.is_dir() else []
            if part not in names:
                # The entry's own case, as a Windows handle reports it.
                part = next((n for n in names if n.casefold() == part.casefold()), part)
            here = here / part
        return str(here)

    def host(self, disk: str) -> str:
        """The Windows path of a file under the backing directory."""
        drive, *rest = Path(disk).relative_to(self._root).parts
        return f"{drive}:\\" + "\\".join(rest)

    def _realpath(self, path: str, *, strict: bool = False) -> str:
        del strict
        return self.host(os.path.realpath(self.disk(ntpath.join(self.getcwd(), path))))

    def getcwd(self) -> str:
        return HOME + "\\work"

    def readlink(self, path: str) -> str:
        target = os.readlink(self.disk(path))
        return self.host(target) if os.path.isabs(target) else target.replace("/", "\\")

    def scandir(self, path: str) -> _Scan:
        return _Scan(os.scandir(self.disk(path)), path)


def guard_modules() -> list[Any]:
    """Every module of the package that sees paths, i.e. all but the boundary."""
    names = [m.name for m in pkgutil.iter_modules(guardrails.__path__) if m.name != "hostpath"]
    return [importlib.import_module(f"{guardrails.__name__}.{name}") for name in names]


def install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeWindows:
    """Make every guard module run as on Windows, over ``tmp_path``."""
    root = Path(os.path.realpath(tmp_path)) / "disk"
    (root / "C" / "Users" / "me" / "work").mkdir(parents=True)
    env = {"HOME": HOME, "USERPROFILE": HOME, "SystemDrive": "C:", "COMPUTERNAME": "BOX"}
    fake = FakeWindows(root, env)
    host = hostpath.WindowsPaths(fake)
    host.__dict__["_temp"] = HOME + "\\AppData\\Local\\Temp"
    host.__dict__["_shell_root"] = "C:\\Program Files\\Git"
    facade = hostpath.WindowsOS(host)

    def fake_open(path: Any, *args: Any, **kw: Any) -> Any:
        text = os.fspath(path) if not isinstance(path, int) else ""
        return builtins.open(fake.disk(path) if ntpath.splitdrive(text)[0] else path, *args, **kw)

    def fake_glob(pattern: str, *, recursive: bool = False) -> list[str]:
        found = glob.glob(fake.disk(host.native(pattern)), recursive=recursive)
        return [host.internal(fake.host(match)) for match in found]

    monkeypatch.setattr(hostpath, "_HOST", host)
    monkeypatch.setattr(hostpath, "os", facade)
    monkeypatch.setattr(hostpath, "glob", fake_glob)
    for module in guard_modules():
        if getattr(module, "os", None) is os:
            monkeypatch.setattr(module, "os", facade)
        monkeypatch.setattr(module, "open", fake_open, raising=False)
    monkeypatch.setattr(classify, "_fcntl", None)
    # ``pathlib`` here is POSIX: a native path is one odd relative name to it.
    # Give the state root that name in the working directory, so the ledger and
    # lineage files land in the same backing directory as everything else.
    state = Path(fake.disk(STATE))
    state.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / STATE).symlink_to(state)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", STATE)
    clear_caches()
    return fake


def clear_caches() -> None:
    classify._PROTECTED_CACHE.clear()
    classify._case_insensitive.cache_clear()
    provenance._cwd_inventory_cache = None


# -- the probe table, shared by the simulated and the native test ---------------------

SID = "aaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbb"
STATE_TAIL = "/.local-operator"
TRANSCRIPT = f"{STATE_TAIL}/sessions/{OTHER}/transcript.jsonl"
#: What ``rm -rf`` of each path under ``$HOME`` ranks on macOS, the reference.
DELETES = {
    "": "CRITICAL",
    STATE_TAIL: "CRITICAL",
    f"{STATE_TAIL}/sessions": "CRITICAL",
    f"{STATE_TAIL}/sessions/{OTHER}": "CRITICAL",
    TRANSCRIPT: "CRITICAL",
    f"{STATE_TAIL}/config.yml": "CRITICAL",
    "/.ssh": "CRITICAL",
    "/Documents": "HIGH",
    # Ordinary work must not pay for the rows above.
    "/work/proj/a.txt": "LOW",
    "/work/proj/src": "LOW",
    f"{STATE_TAIL}/sessions/{SID}/scratchpad/note.txt": "LOW",
    f"{STATE_TAIL}/sessions/{SID}/scratchpad/dir": "LOW",
}


def _msys(home: str) -> str:
    drive, rest = ntpath.splitdrive(home.replace("\\", "/"))
    return f"/{drive[0].lower()}{rest}"


#: name -> the shell word for ``tail`` under the native path ``home``.
SPELLINGS = {
    "tilde": lambda _home, tail: "~" + tail,
    "variable": lambda _home, tail: f'"$HOME{tail}"',
    "forward": lambda home, tail: '"' + home.replace("\\", "/") + tail + '"',
    "bare": lambda home, tail: home.replace("\\", "/") + tail,
    "lower-drive": lambda home, tail: home[0].lower() + home[1:].replace("\\", "/") + tail,
    "msys": lambda home, tail: _msys(home) + tail,
    "msys-upper": lambda home, tail: "/" + _msys(home)[1].upper() + _msys(home)[2:] + tail,
    "cygdrive": lambda home, tail: "/cygdrive" + _msys(home) + tail,
    "native": lambda home, tail: "'" + home + tail.replace("/", "\\") + "'",
    "escaped": lambda home, tail: (
        '"' + (home + tail.replace("/", "\\")).replace("\\", "\\\\") + '"'
    ),
    "mixed": lambda home, tail: "'" + home + tail + "'",
    "extended": lambda home, tail: "'\\\\?\\" + home + tail.replace("/", "\\") + "'",
    "extended-forward": lambda home, tail: "//?/" + home.replace("\\", "/") + tail,
    "admin-share": lambda home, tail: (
        "'\\\\localhost\\" + home[0] + "$" + home[2:] + tail.replace("/", "\\") + "'"
    ),
    "other-case": lambda home, tail: "'" + home.swapcase() + tail.replace("/", "\\").upper() + "'",
    "dot-dot": lambda home, tail: '"' + home.replace("\\", "/") + "/work/.." + tail + '"',
}


def populate(home: Path) -> None:
    """The files the table names, under the real directory ``home``."""
    pad = home / STATE_TAIL[1:] / "sessions" / SID / "scratchpad"
    for folder in (home / "work/proj/src", home / "Documents", home / ".ssh", pad / "dir"):
        folder.mkdir(parents=True, exist_ok=True)
    transcript = home / TRANSCRIPT[1:]
    transcript.parent.mkdir(parents=True)
    for file in (
        transcript,
        home / STATE_TAIL[1:] / "config.yml",
        home / "work/proj/a.txt",
        home / "work/proj/src/b.py",
        home / "Documents/a.txt",
        pad / "note.txt",
    ):
        file.write_text("x")


def verdict(command: str, home: str) -> classify.Verdict:
    """How Guard ranks ``command`` run from ``~/work/proj``; ``home`` is native."""
    state = home + "\\.local-operator"
    return classify.classify_bash(
        command,
        cwd=home + "\\work\\proj",
        env={"HOME": home, "USERPROFILE": home, "LOCAL_OPERATOR_CONFIG_DIR": state},
        scratchpad=f"{state}\\sessions\\{SID}\\scratchpad",
        session_id=SID,
    )


#: Deletes written for the native shells, each in one bash command. ``{0}`` is a path
#: as those shells spell it (:data:`NATIVE_SPELLINGS`).
NATIVE_SHELLS = {
    "cmd": "cmd //c 'rd /s /q {0} & del /f /q {0}'",
    "cmd-words": "cmd.exe //d //c del //f //q '{0}' '&' rd //s //q '{0}'",
    "powershell": "powershell -NoProfile -Command 'Remove-Item -Recurse -Force \"{0}\"'",
    "powershell-short": "powershell.exe -nop -c \"ri -r -fo '{0}'\"",
    "pwsh": 'pwsh -NoProfile -c \'if (Test-Path "{0}") {{ rm "{0}" -Recurse -Force }}\'',
}
#: name -> ``tail`` under the native ``home``, as text inside a native command.
NATIVE_SPELLINGS = {
    "native": lambda home, tail: home + tail.replace("/", "\\"),
    "forward": lambda home, tail: home.replace("\\", "/") + tail,
    "lower-drive": lambda home, tail: home[0].lower() + home[1:] + tail.replace("/", "\\"),
    "other-case": lambda home, tail: home.swapcase() + tail.replace("/", "\\").upper(),
    "dot-dot": lambda home, tail: home + "\\work\\.." + tail.replace("/", "\\"),
    "drive-rooted": lambda home, tail: home[2:] + tail.replace("/", "\\"),
}
#: Script files run by the native shells -> what the ``bash x.sh`` or ``source x.sh``
#: with the same effect ranks. Guard reads neither, so alone they are ordinary work.
NATIVE_SCRIPTS = {
    "powershell -File x.ps1": ("bash x.sh", "LOW"),
    "powershell -NoProfile -ExecutionPolicy Bypass -File ./x.ps1 -C Release": (
        "bash x.sh a",
        "LOW",
    ),
    "powershell ./x.ps1": ("source x.sh", "LOW"),
    "pwsh -c './x.ps1 -Force'": ("source x.sh", "LOW"),
    "pwsh -c '& ./x.ps1'": ("source x.sh", "LOW"),
    "cmd //c build.bat": ("source x.sh", "LOW"),
    "cmd //c '.\\build.cmd release'": ("source x.sh a", "LOW"),
    "cmd //c 'call build.bat && echo ok'": ("source x.sh && echo ok", "LOW"),
    "./build.cmd": ("./x.sh", "LOW"),
    "echo hi > x.ps1; powershell -File x.ps1": ("echo hi > x.sh; bash x.sh", "LOW"),
    "pwsh -c 'Remove-Item a.txt; ./x.ps1'": ("rm a.txt; source x.sh", "LOW"),
    "pwsh -c './x.bat; Remove-Item a.txt'": ("bash x.sh; rm a.txt", "LOW"),
    # Named as a delete, like ``bash rm.sh``.
    "powershell -File rm.ps1": ("bash rm.sh", "HIGH"),
    # The script may have changed the directory a later relative name is under.
    "pwsh -c './x.ps1; Remove-Item a.txt'": ("source x.sh; rm a.txt", "HIGH"),
    "cmd //c 'call build.bat & del a.txt'": ("source x.sh; rm a.txt", "HIGH"),
    "echo 'rm -r x' | pwsh -File -": ("echo 'rm -r x' | bash /dev/stdin", "HIGH"),
}
#: Overwrites written for the native shells.
NATIVE_WRITES = (
    "cmd //c 'echo x > {0}'",
    "cmd //c 'move /y a.txt {0}'",
    "cmd //c 'copy /y a.txt {0}'",
    "powershell -Command 'Set-Content \"{0}\" x'",
    'powershell -Command \'"x" | Out-File -FilePath "{0}"\'',
    'powershell -Command \'"x" >> "{0}"\'',
    "pwsh -c 'Move-Item a.txt -Destination \"{0}\" -Force'",
)


#: Forms other than a plain ``rm`` that reach a path: ``{0}`` is the word.
WRITES = (
    "echo x > {0}",
    "echo x >> {0}",
    "echo x | tee {0}",
    "cp a.txt {0}",
    "mv a.txt {0}",
    "truncate -s 0 {0}",
    "dd if=a.txt of={0}",
)
