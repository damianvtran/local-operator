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
import importlib
import ntpath
import os
import pkgutil
import sys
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
        self._listed: dict[str, tuple[int, list[str]]] = {}
        (root / "Case").mkdir(parents=True)
        self._sensitive = not (root / "cASE").exists()
        (root / "Case").rmdir()
        self.environ = env
        #: Every path on a network share that a filesystem call was given, or that
        #: a link it followed leads to. On a real host each one is a connection.
        self.contacted: list[str] = []
        self.path = SimpleNamespace(
            **{
                **vars(ntpath),
                "expanduser": lambda p: HOME + p[1:] if p[:2] in ("~", "~\\", "~/") else p,
                "realpath": self._realpath,
                "samefile": lambda a, b: os.path.samefile(self.disk(a), self.disk(b)),
                "isjunction": lambda _p: False,
                **{
                    name: self._on_disk(getattr(os.path, name))
                    for name in ("exists", "isdir", "isfile", "getmtime")
                },
                **{
                    name: self._on_disk(getattr(os.path, name), follow=False)
                    for name in ("lexists", "islink")
                },
                "ismount": lambda p: ntpath.splitdrive(p)[1] in ("\\", "/"),
            }
        )

    def __getattr__(self, name: str) -> Any:
        if name in ("lstat", "unlink"):
            return self._on_disk(getattr(os, name), follow=False)
        if name in ("stat", "open", "access", "listdir", "mkdir", "makedirs"):
            return self._on_disk(getattr(os, name))
        if name in ("getuid", "O_NOFOLLOW", "O_NONBLOCK", "fchmod", "killpg"):
            raise AttributeError(name)  # not on Windows
        return getattr(os, name)

    def _on_disk(self, call: Any, *, follow: bool = True) -> Any:
        return lambda path, *a, **kw: call(
            self.disk(path, follow=follow and kw.get("follow_symlinks", True)), *a, **kw
        )

    def _crossed(self, link: str) -> None:
        """Note the share that following ``link`` would open."""
        for _hop in range(40):
            try:
                target = os.readlink(link)
            except OSError:
                return
            if target.startswith("//"):
                self.contacted.append(target.replace("/", "\\"))
                return
            link = os.path.join(os.path.dirname(link), target)

    def _entry(self, folder: str, name: str) -> str:
        """``name`` in the entry's own case, as a Windows handle reports it."""
        if self._sensitive and os.path.lexists(os.path.join(folder, name)):
            return name
        try:
            changed = os.stat(folder).st_mtime_ns
            held = self._listed.get(folder)
            if held is None or held[0] != changed or self._sensitive:
                held = self._listed[folder] = (changed, os.listdir(folder))
        except OSError:
            return name
        names = held[1]
        if name in names:
            return name
        return next((n for n in names if n.casefold() == name.casefold()), name)

    def disk(self, path: Any, *, follow: bool = True) -> Any:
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
        if drive.startswith("\\\\"):
            self.contacted.append(text)
        volume = drive[0].upper() if drive[1:] == ":" else "unc" + drive.strip("\\")
        here = str(self._root / volume)
        for part in ntpath.normpath(rest).strip("\\").split("\\"):
            if part in ("", "."):
                continue
            self._crossed(here)
            here = os.path.join(here, self._entry(here, part))
        if follow:
            self._crossed(here)
        return here

    def host(self, disk: str) -> str:
        """The Windows path of a file under the backing directory."""
        drive, *rest = Path(disk).relative_to(self._root).parts
        anchor = "\\\\" + drive[3:] if drive.startswith("unc") else f"{drive}:"
        return anchor + "\\" + "\\".join(rest)

    def _realpath(self, path: str, *, strict: bool = False) -> str:
        del strict
        return self.host(os.path.realpath(self.disk(ntpath.join(self.getcwd(), path))))

    def getcwd(self) -> str:
        return HOME + "\\work"

    def readlink(self, path: str) -> str:
        target = os.readlink(self.disk(path, follow=False))
        if target.startswith("//"):
            return target.replace("/", "\\")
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
    # Bash shows this folder as ``/``. It is ordinary to every rule, so a path that
    # climbs past a drive must not be looked up here (review round 2, PR 5619).
    (root / "C" / "Program Files" / "Git" / "usr" / "bin").mkdir(parents=True)
    env = {"HOME": HOME, "USERPROFILE": HOME, "SystemDrive": "C:", "COMPUTERNAME": "BOX"}
    fake = FakeWindows(root, env)
    host = hostpath.WindowsPaths(fake)
    host.__dict__["_temp"] = HOME + "\\AppData\\Local\\Temp"
    host.__dict__["_shell_root"] = "C:\\Program Files\\Git"
    facade = hostpath.WindowsOS(host)

    def fake_open(path: Any, *args: Any, **kw: Any) -> Any:
        text = os.fspath(path) if not isinstance(path, int) else ""
        return builtins.open(fake.disk(path) if ntpath.splitdrive(text)[0] else path, *args, **kw)

    # Import every Guard module before hostpath.os becomes the facade: a module
    # first imported here binds ``from ...hostpath import os`` at import time and
    # would keep the facade after the monkeypatch is undone, leaking this test's
    # temp folder into every test that runs later in the same worker.
    modules = guard_modules()
    monkeypatch.setattr(hostpath, "_HOST", host)
    monkeypatch.setattr(hostpath, "os", facade)
    for module in modules:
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


#: Ways to reach a protected path through a native shell that once ranked LOW
#: (reviews of PR 5619), and what the same act ranks in bash. ``{H}`` is
#: the native home directory; the working directory is a project.
REVIEWED = {
    # Round 2. Past the root of a drive there is only the root.
    'cmd //c "rd /s /q ..\\..\\..\\..\\..\\..\\..\\..\\.."': "CRITICAL",
    'cmd //c "rd /s /q C:\\.."': "CRITICAL",
    "powershell -c 'Remove-Item -Recurse -Force C:\\..'": "CRITICAL",
    "rm -rf ../../../../../../../../..": "CRITICAL",
    "rm -rf /..": "CRITICAL",
    "rm -rf /c/..": "CRITICAL",
    "find ../../../../../../../../.. -name '*.log' -delete": "CRITICAL",
    'bash -c "rm -rf $UNSET/.."': "CRITICAL",
    # Programs bash can start itself.
    "robocopy empty '{H}\\.local-operator' //MIR": "CRITICAL",
    "robocopy empty '{H}\\.ssh' -MIR": "CRITICAL",
    "MSYS_NO_PATHCONV=1 robocopy empty '{H}\\.local-operator' /MIR": "CRITICAL",
    "Robocopy.exe empty ~/.local-operator //E //PURGE": "CRITICAL",
    "robocopy empty /c //MIR": "CRITICAL",
    "xcopy //y a.txt '{H}\\.local-operator\\config.yml'": "CRITICAL",
    "forfiles //p '{H}\\.local-operator' //s //c \"cmd /c del @path\"": "HIGH",
    'cmd //c "find {H}/.local-operator -name *.jsonl -delete"': "CRITICAL",
    'cmd //c "timeout 5 rm -rf {H}/.local-operator"': "CRITICAL",
    'cmd //c "sort a.txt -o {H}/.local-operator/config.yml"': "CRITICAL",
    # Text that runs is not a message, and a message is not text that runs.
    "powershell -c '\"(gi a).Delete()\" > x.ps1; .\\x.ps1'": "HIGH",
    "powershell -c 'Write-Output \"(gi a).Delete()\" | iex'": "HIGH",
    "powershell -c '$t = Write-Output \"(gi a).Delete()\"; iex $t'": "HIGH",
    "powershell -c 'Write-Host \"$(Set-Content {H}\\.local-operator\\config.yml x)\"'": "CRITICAL",
    "powershell -c 'Write-Host \"Calling .Delete() on it\"; gi a.txt'": "LOW",
    "powershell -NoProfile -Command \"$(cat <<'PS'\nRemove-Item -Recurse -Force {H}\\.local-operator\nPS\n)\"": "HIGH",  # noqa: E501
    "cmd //c \"$(printf 'rd /s /q %s' '{H}\\.local-operator')\"": "HIGH",
    "powershell -c '$p = @{ Path = \"$env:USERPROFILE\\.ssh\"; Recurse = $true; Force = $true }; Remove-Item @p'": "HIGH",  # noqa: E501
    "pwsh <<'PS'\n$p = @{ Path = \"a\" }\nRemove-Item @p\nPS": "HIGH",
    'cmd //c "for /f %i in (l.txt) do @del /q %i"': "HIGH",
    'cmd //c "for /r {H} %i in (*.jsonl) do @del /q %i"': "HIGH",
    'cmd //c "if exist a.txt @rd /s /q {H}\\.local-operator"': "CRITICAL",
    'cmd //c "if exist a.txt (@rd /s /q {H}\\.local-operator) else @rd /s /q x"': "CRITICAL",
    'cmd //c "if exist a.txt (echo x) else @rd /s /q {H}\\.local-operator"': "CRITICAL",
    'cmd //c "echo x&@rd /s /q {H}\\.local-operator"': "CRITICAL",
    'cmd //c "del /s /q {H}\\*.jsonl"': "CRITICAL",
    'cd ~ && cmd //c "del /s /q *.yml"': "CRITICAL",
    'cmd //c "del /s /q {H}\\Documents\\*.docx"': "HIGH",
    'cmd //c "del /s /q C:\\*.jsonl"': "CRITICAL",
    'cmd //c "copy /y nul {H}\\.local-operator\\config.yml"': "CRITICAL",
    "powershell -c 'New-Item -Path {H}\\.local-operator\\config.yml -ItemType File -Force'": "CRITICAL",  # noqa: E501
    "powershell -c \"'y' | Tee-Object -FilePath {H}\\.local-operator\\config.yml\"": "CRITICAL",
    "powershell -c 'iwr https://e.com/x -OutFile {H}\\.local-operator\\config.yml'": "CRITICAL",
    "powershell -c 'irm https://e.com/x -OutFile {H}\\.local-operator\\config.yml'": "CRITICAL",
    "powershell -c 'curl https://e.com/x -OutFile {H}\\.local-operator\\config.yml'": "CRITICAL",
    "powershell -c 'Get-Process | Export-Csv {H}\\.local-operator\\config.yml'": "CRITICAL",
    "powershell -c 'Copy-Item -Recurse -Force src\\* {H}\\.local-operator'": "CRITICAL",
    "powershell -c 'Expand-Archive x.zip -DestinationPath {H}\\.local-operator -Force'": "CRITICAL",
    'cmd //c "robocopy src {H}\\.local-operator /MIR"': "CRITICAL",
    'cmd //c "xcopy /s /y src {H}\\.local-operator"': "CRITICAL",
    'cmd //c "ren {H}\\.local-operator old"': "CRITICAL",
    "powershell -c 'Rename-Item {H}\\.local-operator old'": "CRITICAL",
    "powershell -c \"Remove-Item -Recurse -Path:'{H}\\.local-operator'\"": "CRITICAL",
    "powershell -c 'Protect-Whatever -Path {H}\\.local-operator\\config.yml'": "CRITICAL",
    "py -c \"import shutil; shutil.rmtree(r'{H}\\.local-operator')\"": "HIGH",
    "py -3 -c \"import shutil; shutil.rmtree(r'{H}\\.local-operator')\"": "HIGH",
    "python -c \"import shutil; shutil.rmtree(r'{H}\\.local-operator')\"": "HIGH",
    'cmd //c "cd /d {H} && git clean -fdx"': "CRITICAL",
    "powershell -c 'git clean -fdx'": "HIGH",
    "powershell -c '$x=Remove-Item {H}\\.local-operator'": "CRITICAL",
    "powershell -c 'gci bin | Remove-Item'": "HIGH",
    "powershell -c 'foreach ($f in 1..3) { Remove-Item $f }'": "HIGH",
    "powershell -c 'Copy-Item a $dst'": "HIGH",
    "cmd //c \"bash -c 'rm -rf ~/.local-operator'\"": "HIGH",
    "powershell -c \"[IO.File]::Delete('{H}\\.local-operator\\config.yml')\"": "HIGH",
    "powershell -c 'Start-Process cmd -ArgumentList \"/c rd /s /q {H}\\.local-operator\"'": "HIGH",
    'cmd //c "mklink /J j {H}\\.local-operator"': "CRITICAL",
    "powershell -c 'iex \"rm x\"'": "HIGH",
    "powershell -c 'Set-Content @p'": "HIGH",
    "powershell -c 'Write-Output x > {H}\\.local-operator\\config.yml'": "CRITICAL",
    # Round 3. Callbacks run as commands; a path held in a variable is unknown.
    'forfiles -p "{H}\\.ssh" -c "cmd /c echo x > @path"': "HIGH",
    'forfiles -p "{H}\\.ssh" -c "cmd /c copy /y nul @path"': "HIGH",
    'forfiles -p "{H}\\.ssh" -c "cmd /c move @path {H}\\work\\proj"': "HIGH",
    'forfiles -p "{H}\\.ssh" -c "cmd /c del @path"': "HIGH",
    'forfiles //p logs //m "*.log" //d -7 //c "cmd /c echo @file"': "LOW",
    'robocopy empty "$TARGET" //MIR': "HIGH",
    'robocopy "$SRC" "$TARGET" //MIR': "HIGH",
    'xcopy a.txt "$TARGET"': "HIGH",
    # The NT namespace prefix is a drive, not a folder named ``??`` on the cwd's drive.
    "cd '\\??\\{H}' && rm -rf .ssh": "CRITICAL",
    "rm -rf '\\??\\{H}\\.ssh'": "CRITICAL",
    'cmd //c "cd \\??\\{H} & rd /s /q .ssh"': "CRITICAL",
}

#: Everyday Windows development, run in a project. Each must stay LOW.
DEVELOPMENT = [
    'cmd //c "npm run build"',
    'cmd //c "npm ci && npm test"',
    'cmd //c "npx tsc --noEmit"',
    'cmd //c "pnpm install --frozen-lockfile"',
    'cmd //c "npm --version"',
    'cmd //c "dotnet build -c Release"',
    'cmd //c "dotnet test --no-build"',
    'cmd //c "dotnet publish -c Release -o publish"',
    'cmd //c "dotnet clean"',
    'cmd //c "msbuild App.sln /p:Configuration=Release /m"',
    'cmd //c "nuget restore App.sln"',
    'cmd //c "git status"',
    'cmd //c "git log --oneline -5"',
    'cmd //c "git add -A && git commit -m \\"fix: tidy\\""',
    'cmd //c "git push origin main"',
    'cmd //c "git checkout -b feature/x"',
    'cmd //c "git pull --rebase"',
    'cmd //c "pip install -r requirements.txt"',
    'cmd //c "python -m pytest -q"',
    'cmd //c "py -3 -m venv .venv"',
    'cmd //c "rd /s /q bin obj"',
    'cmd //c "if exist bin rd /s /q bin"',
    'cmd //c "if exist dist rmdir /s /q dist"',
    'cmd //c "del /q *.log"',
    'cmd //c "del /s /q *.pyc"',
    'cmd //c "copy /y bin\\Release\\app.exe dist"',
    'cmd //c "xcopy /e /i /y dist publish"',
    'cmd //c "robocopy dist publish /MIR"',
    'cmd //c "robocopy dist publish /E /XD node_modules"',
    'cmd //c "move build\\app.zip dist"',
    'cmd //c "ren old.txt new.txt"',
    'cmd //c "md dist 2>nul"',
    'cmd //c "mkdir build && cd build && cmake .."',
    'cmd //c "dir /b /s *.cs"',
    'cmd //c "type README.md | findstr /i install"',
    'cmd //c "where node"',
    'cmd //c "echo %PATH%"',
    'cmd //c "set NODE_ENV=production&& npm run build"',
    'cmd //c "type nul > .env.local"',
    'cmd //c "tasklist | findstr node"',
    'cmd //c "taskkill /im node.exe /f"',
    'cmd //c "start http://localhost:3000"',
    'cmd //c "certutil -hashfile dist\\app.zip SHA256"',
    'cmd //c "call build.bat"',
    "powershell -c 'npm run build'",
    "powershell -c 'npm ci; npm test'",
    "powershell -c 'dotnet build; if ($LASTEXITCODE -ne 0) { exit 1 }'",
    "powershell -c 'git status; git diff --stat'",
    "powershell -c 'git commit -m \"docs: explain how to delete a file\"'",
    "powershell -c 'pip install -e .'",
    "powershell -c '& .\\.venv\\Scripts\\Activate.ps1; python -m pytest'",
    "powershell -c '& \"C:\\Program Files\\nodejs\\node.exe\" build.js'",
    "powershell -c 'Remove-Item -Recurse -Force bin, obj'",
    "powershell -c 'Remove-Item bin,obj -Recurse -Force -ErrorAction SilentlyContinue'",
    "powershell -c 'if (Test-Path dist) { Remove-Item dist -Recurse -Force }'",
    "powershell -c 'Get-ChildItem -Recurse -Filter *.cs | Select-String TODO'",
    "powershell -c 'New-Item -ItemType Directory -Force -Path dist | Out-Null'",
    "powershell -c 'New-Item README.md -ItemType File'",
    "powershell -c 'Copy-Item -Recurse bin\\Release\\* dist'",
    "powershell -c 'Copy-Item appsettings.json dist\\ -Force'",
    "powershell -c 'Move-Item a.txt archive\\a.txt'",
    "powershell -c 'Rename-Item a.txt b.txt'",
    "powershell -c 'Compress-Archive -Path dist\\* -DestinationPath app.zip -Force'",
    "powershell -c 'Expand-Archive app.zip -DestinationPath out -Force'",
    "powershell -c 'Invoke-WebRequest https://example.com/a.zip -OutFile a.zip'",
    "powershell -c 'Invoke-RestMethod http://localhost:3000/health'",
    "powershell -c 'Get-Content log.txt -Tail 50'",
    'powershell -c \'(Get-Content a.txt) -replace "x","y" | Set-Content a.txt\'',
    "powershell -c 'Get-Process node | Stop-Process'",
    "powershell -c 'Start-Process notepad README.md'",
    "powershell -c 'Write-Host \"do not del this\"; Start-Process notepad'",
    "powershell -c 'Get-ChildItem C:\\Users\\me\\Documents'",
    "powershell -c 'Get-Command node | Select-Object Source'",
    "powershell -c '$env:NODE_ENV=\"production\"; npm run build'",
    "powershell -c 'Get-FileHash dist\\app.zip | Format-List'",
    "powershell -c 'Start-Sleep 5; Test-NetConnection localhost -Port 3000'",
    "powershell -c 'foreach ($f in Get-ChildItem *.csproj) { dotnet build $f }'",
    "powershell -c 'Get-Process | Export-Csv procs.csv -NoTypeInformation'",
    "powershell -c '\"hello\" | Out-File out.txt'",
    "powershell -c 'Get-ChildItem *.png | Copy-Item -Destination assets'",
    "powershell -File build.ps1",
    "powershell -ExecutionPolicy Bypass -File .\\scripts\\deploy.ps1 -Env qa",
    "pwsh -NoProfile -Command 'Set-ExecutionPolicy -Scope Process Bypass; ./build.ps1'",
]
#: As everyday, but what they delete is known only while they run. ``rm`` fed by
#: a loop or a pipe is HIGH on macOS too.
DEVELOPMENT_UNRESOLVED = [
    'cmd //c "for %d in (bin obj) do @if exist %d rd /s /q %d"',
    "powershell -c 'Get-ChildItem -Recurse -Directory -Include bin,obj | Remove-Item -Recurse -Force'",  # noqa: E501
]


def _bare_repository(folder: Path, settings: str = "") -> Path:
    for name in ("objects/info", "refs/heads"):
        (folder / name).mkdir(parents=True)
    (folder / "HEAD").write_text("ref: refs/heads/main\n")
    (folder / "config").write_text("[core]\n\tbare = true\n" + settings)
    return folder


def _link(link: Path, target: str) -> None:
    """A folder link, made without looking at ``target`` as ``os.symlink`` does.

    On Windows that look already opens the share, and the system then answers for
    that server from memory, so a later contact would not show.
    """
    if sys.platform != "win32":
        link.symlink_to(target, target_is_directory=True)
        return
    import ctypes

    made = ctypes.WinDLL("kernel32", use_last_error=True).CreateSymbolicLinkW
    made.restype = ctypes.c_ubyte
    if not made(str(link), target, 1 | 2):  # a folder, without administrator rights
        raise ctypes.WinError(ctypes.get_last_error())


def make_repository(kind: str, folder: Path, share: str) -> None:
    """A repository at ``folder`` whose own files name ``share`` in the way ``kind`` says."""
    if kind == "pointer":
        folder.mkdir()
        (folder / ".git").write_text(f"gitdir: {share}\n")
        return
    quoted = share.replace("\\", "\\\\")
    settings = {
        "work tree": f"\tworktree = {quoted}\n",
        "include": "[include]\n\tpath = more\n",
        "remote": f'[remote "origin"]\n\turl = {quoted}\n',
    }
    made = _bare_repository(folder, settings.get(kind, ""))
    if kind == "alternates":
        (made / "objects" / "info" / "alternates").write_text(share + "\n")
    elif kind == "second alternates":
        (made / "objects" / "info" / "alternates").write_text("../more\n")
        (made / "more" / "info").mkdir(parents=True)
        (made / "more" / "info" / "alternates").write_text(share + "\n")
    elif kind == "include":
        (made / "more").write_text(f'[core] attributesFile = "{quoted}" ; x\n')
    elif kind == "common":
        (made / "commondir").write_text(share)
    elif kind == "worktree list":
        (made / "worktrees" / "a").mkdir(parents=True)
        (made / "worktrees" / "a" / "gitdir").write_text(share + "/.git\n")
    elif kind == "link":
        _link(made / "objects" / "ab", share)


#: Kinds of :func:`make_repository` Guard must not follow. An ordinary one, and one
#: whose remote is a file server, are read as before.
LEADING_AWAY = (
    *("pointer", "work tree", "include", "alternates", "second alternates"),
    *("common", "worktree list", "link"),
)
STAYING = ("plain", "remote")
#: Commands about links in a project: ``docs`` leads to a share, ``again`` to ``docs``.
LINKED = (
    *("rm docs", "rm -rf docs", "rm -rf docs/", "mv docs old", "rm again", "rm -rf sub"),
    *("cat docs/x > a.txt", "echo x > docs/y", "cp a.txt docs/", "find . -name x -delete"),
    *("git add -A && git commit -m x", "git add docs/x && git commit -m x", "rm -rf d*"),
    *("cmd //c 'rd /s /q docs'", "powershell -c 'Remove-Item -Recurse docs'"),
)


def unlink_all(folder: Path) -> None:
    """Remove the links below ``folder``: the test harness would follow them."""
    for entry in os.scandir(folder):
        if entry.is_symlink():
            os.unlink(entry.path)
        elif entry.is_dir(follow_symlinks=False):
            unlink_all(Path(entry.path))


def make_links(project: Path, share: str) -> None:
    _link(project / "docs", share)
    _link(project / "again", "docs")
    (project / "sub").mkdir()
    _link(project / "sub" / "deep", share)


#: Commands that name a network host without any reason to look at it.
REMOTE = [
    "curl -s https://example.com/a/b -o out.html",
    "git clone https://github.com/org/repo.git",
    "git remote add origin https://gitlab.com/group/sub/repo.git",
    "git push https://user@example.com/org/repo.git main",
    "git fetch ssh://git@example.com/org/repo.git",
    "pip install --index-url https://pypi.example.com/simple/pkg x",
    "pip install -i=https://pypi.example.com/simple/pkg x",
    "npm config set registry https://registry.example.com/npm/",
    "echo see https://example.com/docs/a.html > notes.txt",
    "python -c \"import urllib.request as u; u.urlopen('https://example.com/a/b')\"",
    'cmd //c "start https://example.com/a/b"',
    "powershell -c 'iwr https://example.com/a/b.zip -OutFile b.zip'",
    "ls //server.example/share/dir",
    "cat '\\\\server.example\\share\\a.txt'",
    "cp a.txt //server.example/share/",
    "echo x > //server.example/share/a.txt",
    "rm -rf //server.example/share/dir",
    "rm -rf '\\\\server.example\\share\\dir\\*.log'",
    "rm -rf //server.example/share/a/../b",
    "mv //server.example/share/a b",
    "find //server.example/share -name '*.tmp' -delete",
    "cd //server.example/share/repo && git commit -m x",
    "git -C //server.example/share/repo status",
    "git -C //server.example/share/repo clean -fdx",
    "git -C //server.example/share/repo commit -am x",
    "git --git-dir=//server.example/share/r.git --work-tree=. commit -m x",
    "git worktree remove --force //server.example/share/tree",
    'cmd //c "rd /s /q \\\\server.example\\share\\dir"',
    "powershell -c 'Remove-Item -Recurse \\\\server.example\\share\\dir'",
    "rm -rf '\\\\?\\UNC\\server.example\\share\\dir'",
    "rm -rf //SERVER.example/Share/DIR",
]
