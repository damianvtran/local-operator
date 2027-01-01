"""``lop update`` on Windows: the install lock, and replacing a ``lop`` that is running.

The update runs from the environment it replaces, so the native tests do too: a small
``local-operator`` made here is installed by the real ``uv``, offline, and updates itself
through the real code. The native job (``xplat-probe-windows``) runs those. Being killed
or interrupted at EVERY step is tried on an install of plain files, on any platform.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import cli, install_health
from local_operator import install_transaction as tx
from local_operator import procstate, update, windows_install

WINDOWS = procstate.is_windows()
CHECKOUT = Path(__file__).resolve().parents[2]
native = pytest.mark.skipif(
    not WINDOWS or shutil.which("uv") is None, reason="replaces a running lop.exe with uv"
)

#: The stand-in for lop. ``update`` runs the real replacement from inside its own
#: environment and then imports a module it had not needed yet.
_APP = """
import json, os, subprocess, sys
VERSION = "@"

def main():
    from importlib import metadata
    from local_operator.windows_install import release_launcher
    metadata.version("local-operator")  # opens lop.exe, as an import in the real one may
    release_launcher()  # what cli.main does first
    metadata.version("local-operator")
    if sys.argv[1] == "--version":
        print(VERSION)
    elif sys.argv[1] == "wait":
        print("ready", flush=True)
        sys.stdin.read()
    elif sys.argv[1] == "update":
        update(json.loads(sys.argv[2]))
    else:
        sys.exit("unknown command")

def update(case):
    from pathlib import Path
    from local_operator import install_transaction, windows_install
    root, calls = Path(sys.prefix), []

    def install(argv, env):
        calls.append(env["UV_TOOL_DIR"])
        if len(calls) > 1 and case["second"] == "breaks":
            (root / "half").mkdir(parents=True)
            (root / "half" / "new.txt").write_text("left by the installer")
            return 2
        child = subprocess.Popen(argv, env=env)
        if len(calls) > 1 and os.environ.get("LOP_KILL") == "uv":
            os._exit(9)  # and uv goes on without us
        return child.wait()

    def check(environment):
        if len(calls) > 1 and case["second"] == "unhealthy":
            return "it does not start"
        return "" if (environment / "uv-receipt.toml").is_file() else "no receipt"

    held = open(root / "uv-receipt.toml") if case["second"] == "held" else None
    try:
        windows_install.replace_running_install(
            root, version=case["version"], stable_root=Path(case["stable"]),
            attempts=[[*case["uv"], "local-operator==" + case["version"]]],
            install=install, check=check, admit=lambda: None,
        )
        error = ""
    except install_transaction.InstallTransactionError as exc:
        error = str(exc)
    from lop_app import late
    print(json.dumps({"error": error, "late": late.VERSION, "calls": len(calls)}))
"""


#: Runs in every Python started here. ``LOP_KILL=text:2`` ends the process right before
#: its second rename to a path with that text in it, as a kill or a power cut would.
_KILLER = """
import os
text, _, count = os.environ.get("LOP_KILL", "").rpartition(":")
if text:
    seen = []
    def dying(real):
        def wrapper(source, target, *rest, **options):
            if text in os.fspath(target).replace(os.sep, "/"):
                seen.append(target)
                if len(seen) == int(count):
                    os._exit(9)
            return real(source, target, *rest, **options)
        return wrapper
    os.rename, os.replace = dying(os.rename), dying(os.replace)
"""


def _wheel(folder: Path, version: str) -> None:
    info = f"local_operator-{version}.dist-info"
    files = {
        "lop_app/__init__.py": _APP.replace("@", version),
        "lop_app/late.py": f'VERSION = "{version}"\n',
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\n"
        "lop = lop_app:main\nlocal-operator = lop_app:main\n",
    }
    record = "".join(
        f"{name},sha256={_digest(text)},{len(text.encode())}\n" for name, text in files.items()
    )
    files[f"{info}/RECORD"] = f"{record}{info}/RECORD,,\n"
    with zipfile.ZipFile(folder / f"local_operator-{version}-py3-none-any.whl", "w") as wheel:
        for name, text in files.items():
            wheel.writestr(name, text)


def _digest(text: str) -> str:
    digest = hashlib.sha256(text.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


class Machine:
    """One user's uv tool directory with version 1 of the stand-in installed."""

    def __init__(
        self,
        base: Path,
        *,
        wheels: Path | None = None,
        uv_cache: Path | None = None,
    ) -> None:
        self.tools, self.bin, self.stable = base / "tools", base / "bin", base / "stable"
        self.root = self.tools / "local-operator"
        if wheels is None:
            wheels = base / "wheels"
            wheels.mkdir()
            for version in ("1", "2"):
                _wheel(wheels, version)
        self.wheels = wheels
        cache_dir = uv_cache if uv_cache is not None else (base / "cache")
        (base / "sitecustomize.py").write_text(_KILLER)
        self.base = base
        self.env = {
            **os.environ,
            "PATH": os.pathsep.join((str(self.bin), os.environ["PATH"])),
            "UV_TOOL_DIR": str(self.tools),
            "UV_TOOL_BIN_DIR": str(self.bin),
            "UV_CACHE_DIR": str(cache_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join((str(base), str(CHECKOUT))),
        }
        self.uv = ["uv", "tool", "install", "--force", "--offline", "--no-index"]
        self.uv += ["--python", sys.executable, "--find-links", str(wheels)]
        subprocess.run([*self.uv, "local-operator==1"], env=self.env, check=True)
        self.lop = self.bin / "lop.exe"

    def run(self, *arguments: str) -> str:
        done = subprocess.run(
            [str(self.lop), *arguments], env=self.env, capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout.strip()

    def update(self, *, version: str = "2", second: str = "works") -> dict[str, Any]:
        case = {
            "version": version,
            "second": second,
            "uv": self.uv,
            "stable": str(self.stable),
        }
        return json.loads(self.run("update", json.dumps(case)).splitlines()[-1])

    def killed_update(self, kill: str, *, second: str = "works") -> None:
        case = {"version": "2", "second": second, "uv": self.uv, "stable": str(self.stable)}
        done = subprocess.run(
            [str(self.lop), "update", json.dumps(case)],
            env={**self.env, "LOP_KILL": kill},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 9, f"was not killed: {done.stdout}{done.stderr}"

    def typed(self, shell: str, kill: str = "") -> subprocess.CompletedProcess[str]:
        """What a person sees who types ``lop --version`` and nothing else."""
        git = Path(os.environ.get("ProgramFiles", "C:/Program Files"), "Git/bin/bash.exe")
        argv = {
            "cmd": ["cmd", "/d", "/c", "lop --version"],
            "powershell": ["powershell", "-NoProfile", "-Command", "lop --version"],
            "git-bash": [str(git), "-c", "lop --version"],
        }[shell]
        env = {**self.env, "LOP_KILL": kill}
        return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)

    def reinstall(self) -> None:
        """Put version 1 back, whole, for the next damaged-repair case."""
        for path in (self.tools, self.bin, self.stable):
            shutil.rmtree(path, ignore_errors=True)
        subprocess.run([*self.uv, "local-operator==1"], env=self.env, check=True)
        self.lop = self.bin / "lop.exe"

    def stand_ins(self) -> list[str]:
        return sorted(path.name for path in self.bin.iterdir() if path.suffix != ".exe")

    def files(self) -> dict[str, bytes]:
        found = {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        return {**found, "lop": self.lop.read_bytes()}


@pytest.fixture(scope="module")
def _shared_uv_assets(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Share immutable stand-in wheels and uv cache across tests in this worker."""
    root = tmp_path_factory.mktemp("windows-install-assets")
    wheels = root / "wheels"
    wheels.mkdir()
    for version in ("1", "2"):
        _wheel(wheels, version)
    uv_cache = root / "uv-cache"
    uv_cache.mkdir()
    return wheels, uv_cache


@pytest.fixture
def machine(tmp_path: Path, _shared_uv_assets: tuple[Path, Path]) -> Machine:
    wheels, uv_cache = _shared_uv_assets
    return Machine(tmp_path, wheels=wheels, uv_cache=uv_cache)


@native
def test_a_running_lop_replaces_itself(machine: Machine) -> None:
    outcome = machine.update()
    assert outcome["error"] == ""
    assert machine.run("--version") == "2"
    # The process that did it still runs the old code, so it must finish on the old code.
    assert outcome["late"] == "1"


@native
def test_other_running_copies_do_not_stop_it(machine: Machine) -> None:
    """The case that wrecked the install before: something else is running from it."""
    other = subprocess.Popen(
        [str(machine.lop), "wait"], env=machine.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == b"ready"
        assert machine.update()["error"] == ""
        assert other.poll() is None
        assert machine.run("--version") == "2"
    finally:
        other.communicate(b"", timeout=30)
    # The first update's files are gone once nothing runs them, so they cannot pile up.
    assert machine.update()["error"] == ""
    assert len(list((machine.stable / windows_install.WORK_DIRNAME).iterdir())) == 1


@native
@pytest.mark.parametrize(
    "case, calls",
    [
        pytest.param({"version": "3"}, 1, id="cannot-be-downloaded"),
        pytest.param({"second": "breaks"}, 2, id="installer-fails-halfway"),
        pytest.param({"second": "unhealthy"}, 2, id="new-version-does-not-start"),
        pytest.param(
            {"second": "held"},
            1,
            id="a-file-that-cannot-move",
            marks=pytest.mark.skipif(not WINDOWS, reason="an open file moves freely on POSIX"),
        ),
    ],
)
def test_a_failed_update_leaves_the_old_version_working(
    machine: Machine, case: dict[str, str], calls: int
) -> None:
    before = machine.files()
    outcome = machine.update(**case)
    assert machine.run("--version") == "1"
    assert machine.files() == before
    assert outcome["calls"] == calls and outcome["late"] == "1"
    # The way out has to be complete: what to close, and exactly what to type.
    assert "Close every lop window and background service" in outcome["error"]
    assert windows_install.manual_command(case.get("version", "2")) in outcome["error"]


@native
@pytest.mark.parametrize(
    "shell, kill, second, version",
    [
        pytest.param("cmd", "old/env:1", "works", "1", id="launchers-moved"),
        pytest.param("powershell", "old/env/:3", "works", "1", id="moving-the-environment"),
        pytest.param("git-bash", "uv", "works", "1", id="uv-still-running"),
        pytest.param("cmd", "tools/local-operator:1", "breaks", "1", id="putting-back"),
        pytest.param("cmd", "/machine/bin/lop.exe:1", "works", "2", id="new-version-ready"),
    ],
)
def test_typing_lop_after_a_kill_repairs_it(
    tmp_path: Path,
    _shared_uv_assets: tuple[Path, Path],
    shell: str,
    kill: str,
    second: str,
    version: str,
) -> None:
    (tmp_path / "machine").mkdir()
    wheels, uv_cache = _shared_uv_assets
    machine = Machine(tmp_path / "machine", wheels=wheels, uv_cache=uv_cache)
    # Someone standing in a folder: it cannot be renamed, so its entries go one by one.
    folder = machine.root / "Lib" if kill.startswith("old/env/") else machine.base
    bystander = subprocess.Popen(
        [sys.executable, "-c", "input()"], cwd=folder, stdin=subprocess.PIPE
    )
    try:
        machine.killed_update(kill, second=second)
        assert not machine.lop.exists() and "lop.cmd" in machine.stand_ins()
        done = machine.typed(shell)
    finally:
        bystander.communicate(b"\n", timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.split() == [version], done.stderr
    assert machine.stand_ins() == []
    assert machine.update()["error"] == "" and machine.run("--version") == "2"


@native
def test_a_repair_that_is_killed_can_be_typed_again(machine: Machine) -> None:
    machine.killed_update("uv")
    assert machine.typed("cmd", kill="tools/local-operator:1").returncode == 9
    assert machine.typed("cmd").stdout.split() == ["1"]
    assert machine.stand_ins() == []


@native
@pytest.mark.parametrize("stand_in_works", [True, False])
def test_the_installer_script_repairs_an_interrupted_update(
    machine: Machine, stand_in_works: bool
) -> None:
    """It stopped at uv's "Invalid environment" and "Executables already exist"."""
    machine.killed_update("swap.json:2")
    if not stand_in_works:
        shutil.rmtree(machine.stable)
    settings = machine.base / "uv.toml"
    wheels = json.dumps(machine.wheels.as_posix())
    settings.write_text(f"no-index = true\noffline = true\nfind-links = [{wheels}]\n")
    done = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        + [str(CHECKOUT / "scripts/install.ps1")],
        env={
            **machine.env,
            "UV_CONFIG_FILE": str(settings),
            "LOCAL_OPERATOR_PYTHON": sys.executable,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert machine.typed("cmd").stdout.split() == ["2"]


def test_the_recovery_code_needs_nothing_else_of_lop(tmp_path: Path) -> None:
    """A module missing from its list would show only after somebody's update was killed."""
    attempt = tmp_path / "stable/swap/abc"
    windows_install._copy_code(attempt / "code")
    script = (
        "import importlib, sys; sys.path.insert(0, sys.argv[1]);"
        "from local_operator import windows_install as w;"
        "[importlib.import_module('local_operator.' + n[:-3].replace('/', '.'))"
        " for n in w._RECOVERY_CODE]"
    )
    folder = str(attempt / "code")
    subprocess.run([sys.executable, "-I", "-c", script, folder], check=True, timeout=60)
    done = subprocess.run(
        [sys.executable, folder, str(tmp_path), "lop"], capture_output=True, timeout=60
    )
    # No journal and no lop.exe: it says what to run by hand, not a FileNotFoundError.
    assert b"an update stopped partway" in done.stderr and b"ModuleNotFound" not in done.stderr
    assert windows_install.manual_command("").encode() in done.stderr


class Killed(BaseException):
    """The process is gone: nothing it was about to do happens, cleaning up included."""


class PlainInstall:
    """An installed lop made of small files that all say which version they belong to."""

    ENVIRONMENT = ("Scripts/python.exe", "Scripts/lop.exe", "Lib/a/one.py", "Lib/a/two.py")
    ENVIRONMENT += ("Lib/b/three.pyd", "pyvenv.cfg")
    LAUNCHERS = ("lop.exe", "local-operator.exe")

    def __init__(self, base: Path, monkeypatch: pytest.MonkeyPatch, *, busy: bool) -> None:
        self.base, self.monkeypatch = base, monkeypatch
        self.root, self.bin = base / "tools/local-operator", base / "bin"
        self.stable = base / "stable"
        #: Windows refuses to rename a folder with a running file in it.
        self.busy = busy
        self.installs = 0
        self.second_install_fails = False
        self.on_step: Any = lambda: None
        self._install(self.root, self.bin, "1")
        monkeypatch.setattr(os, "fsync", lambda _fd: None)  # only slow here
        monkeypatch.setattr(update, "_STABLE_ROOT", str(self.stable))
        monkeypatch.setattr(update, "_admit_install", lambda: None)
        monkeypatch.setattr(tx, "run_installer", self._run_installer)
        monkeypatch.setattr(
            update,
            "_verify_in_place_install",
            lambda root: SimpleNamespace(ok=self._version_in(root) is not None),
        )
        monkeypatch.setattr(install_health, "verify_install_root", self.health)

    def _install(self, root: Path, launchers: Path, version: str) -> None:
        for path in [*(root / name for name in self.ENVIRONMENT)] + [
            launchers / name for name in self.LAUNCHERS
        ]:
            self.on_step()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(version)
        rows = ", ".join(
            f'{{ name = "{name[:-4]}", install-path = "{(launchers / name).as_posix()}" }}'
            for name in self.LAUNCHERS
        )
        (root / "uv-receipt.toml").write_text(f"[tool]\nentrypoints = [{rows}]\n")

    def _run_installer(self, _argv: list[str], *, env: dict[str, str], **_: Any) -> int:
        self.installs += 1
        fails = self.installs == 2 and self.second_install_fails
        where = Path(env["UV_TOOL_DIR"], "local-operator"), Path(env["UV_TOOL_BIN_DIR"])
        if fails:
            (where[0] / "Lib/a").mkdir(parents=True)
            (where[0] / "Lib/a/one.py").write_text("2")
            return 2
        self._install(*where, "2")
        return 0

    def _version_in(self, root: Path) -> str | None:
        found = {
            p.relative_to(root).as_posix(): p.read_text()
            for p in root.rglob("*.*")
            if p.is_file() and p.name != "uv-receipt.toml"
        }
        versions = set(found.values())
        whole = set(found) == set(self.ENVIRONMENT) and len(versions) == 1
        return versions.pop() if whole and (root / "uv-receipt.toml").is_file() else None

    def version(self) -> str | None:
        """The version whose every file is in place, or ``None``."""
        version = self._version_in(self.root)
        launchers = {p.name: p.read_text() for p in self.bin.glob("*.exe")}
        return version if launchers == dict.fromkeys(self.LAUNCHERS, version) else None

    def health(self, root: Path) -> install_health.InstallHealthReport:
        """What ``verify_install_root`` would answer for this small install."""
        version = self._version_in(root)
        return install_health.InstallHealthReport(
            ok=version is not None,
            install_root=root,
            python=None,
            version=version or "",
            dependency_issues=(),
            runtime_error="" if version else "no working version at root",
            checks=(),
        )

    def assert_typing_lop_finds_something_that_works(self) -> None:
        environment = self._version_in(self.root)
        for name in self.LAUNCHERS:
            launcher = self.bin / name
            if launcher.exists():
                assert launcher.read_text() == environment, f"{name} without its environment"
            else:
                assert launcher.with_suffix(".cmd").is_file(), f"nothing answers to {name}"
                (attempt,) = (self.stable / "swap").iterdir()
                assert self._version_in(attempt / "new/tools/local-operator") == "2"
                assert (attempt / "code/__main__.py").is_file()

    def steps(self, before: Any = lambda: None, after: Any = lambda: None) -> Any:
        """Call ``before`` and ``after`` around every change to the disk."""
        patches = self.monkeypatch.context()
        context = patches.__enter__()
        for name in ("rename", "replace", "unlink", "rmdir", "mkdir"):
            real = getattr(os, name)

            def wrapper(path: Any, *rest: Any, _real: Any = real, **options: Any) -> Any:
                before()
                if self.busy and _real is rename and any(Path(path).rglob("python.exe")):
                    raise PermissionError(13, "a file in it is running", str(path))
                done = _real(path, *rest, **options)
                after()
                return done

            context.setattr(os, name, wrapper)
        return patches

    def update(self) -> None:
        self.installs = 0
        update.replace_running_windows_install(self.root, version="2")

    def restore(self) -> str | None:
        return windows_install.restore_previous(self.root)

    def type_lop(self) -> None:
        """What ``lop.cmd`` runs. ``lop.exe`` itself cannot, being a text file here."""
        if all((self.bin / name).exists() for name in self.LAUNCHERS):
            return
        attempts = list((self.stable / "swap").iterdir())
        with self.monkeypatch.context() as patch:
            patch.setattr(
                windows_install.subprocess, "Popen", lambda *_: SimpleNamespace(wait=lambda: 0)
            )
            arguments = [str(self.bin), "lop", "--version"]
            assert windows_install.recover(attempts[0], arguments) == 0

    def killed(self, at: int, action: Any) -> bool:
        """Run ``action`` and end the process before its step ``at``, if it gets there."""
        left = at

        def step() -> None:
            nonlocal left
            left -= 1
            if left <= 0:
                raise Killed

        self.on_step = step
        patches = self.steps(before=step)
        try:
            action()
        except Killed:
            return True
        except update.UpdateError:
            assert self.second_install_fails
        finally:
            self.on_step = lambda: None
            patches.__exit__(None, None, None)
        return False


rename = os.rename
swaps = pytest.mark.parametrize(
    "busy, fails",
    [
        pytest.param(True, False, id="lop-is-running"),
        pytest.param(False, False, id="whole-folders-move"),
        pytest.param(True, True, id="and-the-install-fails"),
    ],
)


@swaps
def test_a_kill_at_any_step_leaves_a_lop_that_repairs_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool, fails: bool
) -> None:
    """Including kills of the repair itself, each a step further than the one before."""
    at = 0
    for at in range(1, 1000):
        install = PlainInstall(tmp_path / str(at), monkeypatch, busy=busy)
        install.second_install_fails = fails
        if not install.killed(at, install.update):
            break
        install.assert_typing_lop_finds_something_that_works()
        again = 1
        while install.killed(again, install.type_lop):
            install.assert_typing_lop_finds_something_that_works()
            again += 1
        assert install.version() in ("1", "2"), f"killed at step {at}"
        install.second_install_fails = False
        install.update()
        assert install.version() == "2", f"cannot update after a kill at step {at}"
        assert not [p for p in install.bin.iterdir() if p.suffix not in (".exe", ".tmp")]
    assert 30 < at < 999


@swaps
def test_ctrl_c_at_any_step_loses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool, fails: bool
) -> None:
    """It lost whichever file had moved but was not yet noted down, and said nothing."""
    at = 0
    for at in range(1, 1000):
        install = PlainInstall(tmp_path / str(at), monkeypatch, busy=busy)
        install.second_install_fails = fails
        taken = 0

        def step() -> None:
            nonlocal taken
            taken += 1
            if taken in (at, at + 1):  # pressed twice, as people do
                signal.raise_signal(signal.SIGINT)

        patches = install.steps(after=step)
        try:
            install.update()
        except (KeyboardInterrupt, update.UpdateError):
            pass
        finally:
            patches.__exit__(None, None, None)
        assert install.version() in ("1", "2"), f"Ctrl-C at step {at}"
        if taken < at:
            break
    assert 20 < at < 999


def test_a_session_that_became_busy_meanwhile_stops_the_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh update asked once, let go of the lock, and moved files minutes later."""
    install = PlainInstall(tmp_path, monkeypatch, busy=True)
    answers = iter(["", "a session is working"])

    def admit() -> None:
        busy = next(answers)
        if busy:
            raise update.UpdateError(busy)

    monkeypatch.setattr(update, "_admit_install", admit)
    with pytest.raises(update.UpdateError, match="a session is working"):
        install.update()
    assert install.version() == "1"
    assert list((install.stable / "swap").iterdir()) == []


@pytest.mark.skipif(not WINDOWS, reason="elsewhere a mesh update has generations")
def test_a_mesh_update_leaves_the_files_to_whoever_holds_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held_elsewhere: subprocess.Popen[bytes]
) -> None:
    """Two updates at once took each other's files apart."""
    from local_operator.network import meshupdate

    ran: list[Any] = []
    monkeypatch.setattr(update, "_STABLE_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(update, "_admit_install", lambda: None)
    monkeypatch.setattr(windows_install, "replace_running_install", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(tx, "run_installer", lambda *a, **k: ran.append(a))
    with pytest.raises(tx.LockBusy):
        meshupdate._install_classic("9.9.9", runner=None, update_mod=update)
    assert ran == []


@pytest.mark.skipif(not WINDOWS, reason="POSIX runs installers by the PATH it searched")
def test_a_uv_in_the_current_folder_is_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows looks there first, so a cloned repository could take over an update."""
    planted = Path(os.environ["SystemRoot"], "System32/hostname.exe")
    shutil.copy(planted, tmp_path / "uv.exe")
    monkeypatch.chdir(tmp_path)
    said: list[str] = []
    assert tx.run_installer(["uv", "--version"], on_output=said.append, candidate=False) == 0
    assert "".join(said).startswith("uv ")


def test_a_program_is_only_ever_found_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    for folder in (here, there):
        folder.mkdir()
        shutil.copy(sys.executable, folder / "tool.exe")
        (folder / "tool.exe").chmod(0o755)
    monkeypatch.chdir(here)
    for entries in (["."], [""], []):
        monkeypatch.setenv("PATH", os.pathsep.join(entries))
        assert procstate.program_on_path("tool.exe") is None
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(there)]))
    assert procstate.program_on_path("tool.exe") == str(there / "tool.exe")


@pytest.mark.skipif(not WINDOWS, reason="elsewhere uv may replace a running install directly")
@pytest.mark.parametrize("route", ["update", "repair", "mesh"])
def test_every_uv_route_goes_through_the_safe_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """One route left calling uv directly would still wreck the install."""
    from local_operator.network import meshupdate

    seen: list[tuple[Path, str]] = []
    monkeypatch.setattr(update, "_STABLE_ROOT", str(tmp_path / "stable"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(update, "_verify_in_place_install", lambda root: None)
    monkeypatch.setattr(
        windows_install,
        "replace_running_install",
        lambda root, *, version, **_: seen.append((root, version)),
    )
    if route == "update":
        update.perform_upgrade(target="9.9.9", kind=update.InstallKind.UV_TOOL)
    elif route == "repair":
        update._repair_in_place_tree(update.InstallKind.UV_TOOL, tmp_path, target="9.9.9")
    else:
        meshupdate._install_classic("9.9.9", runner=None, update_mod=update)
    assert seen == [(tmp_path, "9.9.9")]


@pytest.mark.skipif(not WINDOWS, reason="a uv install elsewhere has generations")
def test_the_services_step_does_not_point_at_another_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It said to run the update "from the install that owns them": this is that one."""
    monkeypatch.setattr(update, "install_kind", lambda **_: update.InstallKind.UV_TOOL)
    monkeypatch.setattr(update, "_live_serve_records", lambda: {1: object()})
    monkeypatch.setattr("local_operator.services._serves_current_build", lambda *_: False)
    update._run_services_tail(services=True, installed=True)
    said = capsys.readouterr().err
    assert "the install that owns them" not in said
    assert said.strip(), "a daemon was left on the old version and nothing said so"


@pytest.mark.skipif(not WINDOWS, reason="pip and pipx update in place elsewhere")
@pytest.mark.parametrize("kind", [update.InstallKind.PIP, update.InstallKind.PIPX])
def test_installers_without_a_way_back_are_refused_with_the_command(
    kind: update.InstallKind, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[Any] = []
    monkeypatch.setattr(tx, "run_installer", lambda *a, **k: ran.append(a))
    commands = r"pipx upgrade local-operator|-m pip install -U local-operator"
    with pytest.raises(update.UpdateError, match=commands):
        update.perform_upgrade(target="9.9.9", kind=kind)
    with pytest.raises(update.UpdateError, match=commands):
        update._repair_in_place_tree(kind, tmp_path, target="")
    assert ran == []


@pytest.mark.skipif(not WINDOWS, reason="only Windows starts lop from an .exe on sys.path")
def test_lop_lets_go_of_its_launcher_before_anything_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = str(tmp_path / "lop.exe")
    monkeypatch.setattr(sys, "path", [launcher, *sys.path])
    monkeypatch.setattr(sys, "argv", ["lop", "--version"])
    with pytest.raises(SystemExit):
        cli.main()
    assert launcher not in sys.path


@pytest.fixture
def held_elsewhere(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    code = (
        "import sys; from pathlib import Path\n"
        "from local_operator import install_transaction as t\n"
        "with t.transaction(Path(sys.argv[1]), operation='other'):\n"
        "    print('held', flush=True); sys.stdin.read()"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "root")],
        cwd=CHECKOUT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert child.stdout is not None and child.stdout.readline().strip() == b"held"
    yield child
    child.kill()
    child.communicate(timeout=30)


def test_the_install_lock_excludes_another_process_and_dies_with_it(
    tmp_path: Path, held_elsewhere: subprocess.Popen[bytes]
) -> None:
    root = tmp_path / "root"
    with pytest.raises(tx.LockBusy, match="another install mutation owns"):
        with tx.transaction(root, operation="second", timeout=0.2):
            pytest.fail("two processes held the install lock")
    held_elsewhere.kill()
    held_elsewhere.wait(timeout=30)
    with tx.transaction(root, operation="after", timeout=10) as held:
        with tx.transaction(root, operation="nested") as again:
            assert again is held


def test_the_install_lock_refuses_when_the_system_cannot_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(fd: int) -> bool:
        raise OSError(5, "locking is not available on this drive")

    monkeypatch.setattr(tx, "_try_kernel_lock", broken)
    with pytest.raises(tx.LockBusy, match="cannot lock install root"):
        with tx.transaction(tmp_path / "root", operation="unlockable"):
            pytest.fail("ran without the lock")


def test_the_install_lock_refuses_a_second_name_for_its_file(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("KEEP")
    os.link(victim, root / tx.LOCK_NAME)
    with pytest.raises(tx.InstallTransactionError, match="unsafe or changed"):
        with tx.transaction(root, operation="hardlink"):
            pytest.fail("accepted a lock file that is also something else")
    assert victim.read_text() == "KEEP"


@pytest.mark.skipif(not WINDOWS, reason="access lists; the POSIX modes have their own tests")
@pytest.mark.parametrize("grant, allowed", [("(OI)(CI)(M)", False), ("(OI)(CI)(RX)", True)])
def test_the_install_lock_reads_the_windows_access_list(
    tmp_path: Path, grant: str, allowed: bool
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    subprocess.run(["icacls", str(root), "/grant", f"*S-1-1-0:{grant}"], check=True)
    if allowed:
        with tx.transaction(root, operation="readable by others"):
            return
    with pytest.raises(tx.InstallTransactionError, match="is open to S-1-1-0"):
        with tx.transaction(root, operation="writable by others"):
            pytest.fail("accepted an install root that anyone may change")


@native
@pytest.mark.parametrize(
    "damage",
    [
        "journal-missing",
        "journal-short",
        "journal-empty",
        "journal-unknown",
        "code-empty",
        "code-folder-missing",
        "code-file-missing",
        "python-missing",
    ],
)
def test_a_damaged_repair_still_says_what_to_run(machine: Machine, damage: str) -> None:
    """The stand-in prints the manual command before it starts, whatever got damaged."""
    for shell in ("cmd", "powershell", "git-bash"):
        machine.reinstall()
        machine.killed_update("old/env:1")
        attempt = next((machine.stable / windows_install.WORK_DIRNAME).iterdir())
        code = attempt / "code"
        journal = attempt / "swap.json"
        if damage == "journal-missing":
            journal.unlink()
        elif damage == "journal-short":
            journal.write_text("{", encoding="utf-8")
        elif damage == "journal-empty":
            journal.write_text("", encoding="utf-8")
        elif damage == "journal-unknown":
            value = json.loads(journal.read_text(encoding="utf-8"))
            value["unknown"] = 1
            journal.write_text(json.dumps(value), encoding="utf-8")
        elif damage == "code-empty":
            for path in code.rglob("*.py"):
                path.write_text("", encoding="utf-8")
        elif damage == "code-folder-missing":
            shutil.rmtree(code)
        elif damage == "code-file-missing":
            (code / "__main__.py").unlink()
        elif damage == "python-missing":
            (attempt / "new/tools/local-operator/Scripts/python.exe").unlink()
        done = machine.typed(shell)
        output = done.stdout + done.stderr
        assert windows_install.manual_command("2") in output, (damage, shell, output)


def test_a_damaged_journal_does_not_block_later_updates(tmp_path: Path) -> None:
    root, bin_dir, work = (
        tmp_path / "tools/local-operator",
        tmp_path / "bin",
        tmp_path / "stable/swap",
    )
    (bin_dir).mkdir(parents=True)
    root.mkdir(parents=True)
    rows = f'{{ name = "lop", install-path = "{(bin_dir / "lop.exe").as_posix()}" }}'
    (root / "uv-receipt.toml").write_text(f"[tool]\nentrypoints = [{rows}]\n")
    (bin_dir / "lop.exe").write_text("1")
    attempt = work / "abc"
    attempt.mkdir(parents=True)
    (attempt / "swap.json").write_text("{damaged", encoding="utf-8")
    windows_install.settle_earlier(work, root, "2")
    assert not attempt.exists()


def test_the_undo_journal_is_ready_before_a_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    original = install._run_installer

    def full(_argv: list[str], *, env: dict[str, str], **_: Any) -> int:
        install.installs += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    real_write = windows_install.atomic_write_bytes

    def no_room(target: Any, data: bytes, **kw: Any) -> None:
        if Path(target).name == "swap.json" and install.installs:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(target, data, **kw)

    monkeypatch.setattr(tx, "run_installer", full)
    monkeypatch.setattr(windows_install, "atomic_write_bytes", no_room)
    with pytest.raises(update.UpdateError, match="Free some disk space"):
        install.update()
    assert install.version() == "1"
    assert original is not None


def test_a_file_held_at_the_first_move_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    real = windows_install.replace_file
    refused = []

    def briefly_held(source: Any, target: Any) -> None:
        if not refused and Path(target).parent.name == "bin":
            refused.append(True)
            raise PermissionError(13, "a file is held")
        return real(source, target)

    monkeypatch.setattr(windows_install, "replace_file", briefly_held)
    install.update()
    assert install.version() == "2" and refused


def test_windows_services_advice_does_not_point_at_install_migrate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import services

    monkeypatch.setattr(services.procstate, "is_windows", lambda: True)
    monkeypatch.setattr(services, "_inplace_install_kind", lambda: "pipx")
    lines = services._fleet_action_lines([object()], None)
    assert lines == [services.WINDOWS_SERVICES_ADVICE]
    assert "install migrate" not in lines[0] and "Close and reopen" in lines[0]


def _tree(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "busy", [pytest.param(True, id="lop-is-running"), pytest.param(False, id="whole-folders")]
)
def test_a_rollback_restores_the_previous_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=busy)
    install.update()
    assert install.version() == "2"
    (attempt,) = (install.stable / "swap").iterdir()
    assert json.loads((attempt / "swap.json").read_text())["holds"] == "done"

    assert install.restore() == "1"
    assert install.version() == "1"
    # The journal is only let go once the restored tree passed its health check.
    assert not (attempt / "swap.json").exists()
    # What was replaced is moved aside, whole, for the next update to discard.
    assert install._version_in(attempt / "rolledback/env") == "2"
    assert not (attempt / "old/env").exists()
    assert sorted(path.name for path in install.bin.iterdir()) == sorted(PlainInstall.LAUNCHERS)


def test_a_rollback_without_an_accepted_update_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    assert install.restore() is None
    assert install.version() == "1"
    assert not (install.stable / "swap").exists()

    install.second_install_fails = True
    with pytest.raises(update.UpdateError):
        install.update()
    assert install.version() == "1"
    assert install.restore() is None


@pytest.mark.parametrize(
    "damage",
    [
        "swap-damaged",
        "journal-missing",
        "unknown-state",
        "wrong-root",
        "previous-missing",
        "receipt-mismatch",
    ],
)
def test_a_damaged_rollback_record_is_refused_without_moving_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    install.update()
    (attempt,) = (install.stable / "swap").iterdir()
    journal = attempt / "swap.json"
    if damage == "swap-damaged":
        journal.write_text("{damaged", encoding="utf-8")
    elif damage == "journal-missing":
        journal.unlink()
        (attempt / "undo.json").unlink()
    elif damage == "unknown-state":
        value = json.loads(journal.read_text())
        value["holds"] = "sideways"
        journal.write_text(json.dumps(value))
    elif damage == "wrong-root":
        value = json.loads(journal.read_text())
        value["root"] = str(tmp_path / "elsewhere")
        journal.write_text(json.dumps(value))
    elif damage == "previous-missing":
        (attempt / "old/env/Scripts/python.exe").unlink()
    elif damage == "receipt-mismatch":
        receipt = install.root / "uv-receipt.toml"
        # The receipt spells install-paths posix-style on every platform.
        old = install.bin.as_posix()
        receipt.write_text(receipt.read_text().replace(old, old + "-other"))

    before = _tree(tmp_path)
    with pytest.raises(tx.InstallTransactionError, match="cannot roll back"):
        install.restore()
    assert _tree(tmp_path) == before
    assert install.version() == "2"


def test_an_unsettled_journal_is_refused_and_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    install.update()
    (attempt,) = (install.stable / "swap").iterdir()
    journal = attempt / "swap.json"
    value = json.loads(journal.read_text())
    value["holds"] = "new"
    journal.write_text(json.dumps(value))

    with pytest.raises(tx.InstallTransactionError, match="stopped partway"):
        install.restore()
    assert install.version() == "2"
    assert json.loads(journal.read_text())["holds"] == "new"
    assert not (attempt / "rolledback").exists()


def test_a_failed_health_check_keeps_the_record_and_a_whole_previous_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    install.update()
    (attempt,) = (install.stable / "swap").iterdir()

    def unhealthy(root: Path) -> install_health.InstallHealthReport:
        return install_health.InstallHealthReport(
            ok=False,
            install_root=root,
            python=None,
            version="",
            dependency_issues=(),
            runtime_error="it does not start",
            checks=(),
        )

    monkeypatch.setattr(install_health, "verify_install_root", unhealthy)
    with pytest.raises(tx.InstallTransactionError, match="failed its health check"):
        install.restore()
    # The previous tree is back whole, the journal waits for a passing check, and the
    # version that was replaced is still there.
    assert install.version() == "1"
    assert json.loads((attempt / "swap.json").read_text())["holds"] == "rolled-back"
    assert install._version_in(attempt / "rolledback/env") == "2"
    assert sorted(path.name for path in install.bin.iterdir()) == sorted(PlainInstall.LAUNCHERS)

    monkeypatch.setattr(install_health, "verify_install_root", install.health)
    assert install.restore() == "1"
    assert not (attempt / "swap.json").exists()


@pytest.mark.parametrize(
    "busy", [pytest.param(True, id="lop-is-running"), pytest.param(False, id="whole-folders")]
)
def test_a_kill_at_any_step_of_a_rollback_can_be_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    """Killed anywhere, typing lop repairs it and the next rollback still restores 1."""
    at = 0
    for at in range(1, 1000):
        install = PlainInstall(tmp_path / str(at), monkeypatch, busy=busy)
        install.update()
        assert install.version() == "2"
        if not install.killed(at, install.restore):
            break
        install.type_lop()
        assert install.version() in ("1", "2"), f"killed at rollback step {at}"
        assert install.restore() == "1"
        assert install.version() == "1", f"cannot roll back after a kill at step {at}"
        assert not [path for path in install.bin.iterdir() if path.suffix not in (".exe", ".tmp")]
    assert 10 < at < 999


def test_a_swap_accepted_before_the_journal_was_kept_can_still_be_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older versions deleted the journal on acceptance; undo.json and the tree stay."""
    install = PlainInstall(tmp_path, monkeypatch, busy=False)
    install.update()
    (attempt,) = (install.stable / "swap").iterdir()
    (attempt / "swap.json").unlink()
    assert json.loads((attempt / "undo.json").read_text())["holds"] == "old"

    assert install.restore() == "1"
    assert install.version() == "1"
    assert install._version_in(attempt / "rolledback/env") == "2"
