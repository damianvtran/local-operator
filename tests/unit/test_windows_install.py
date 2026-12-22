"""``lop update`` on Windows: the install lock, and replacing a ``lop`` that is running.

The update runs from the environment it replaces, so these tests do too: a small
``local-operator`` made here is installed by the real ``uv``, offline, and updates itself
through the real code. Only on Windows does a running file resist being replaced, so the
native job (``xplat-probe-windows``) is the proof; elsewhere this shows the same moves
work with nothing in their way.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli
from local_operator import install_transaction as tx
from local_operator import procstate, update, windows_install

WINDOWS = procstate.is_windows()
CHECKOUT = Path(__file__).resolve().parents[2]
needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="needs the uv command")

#: The stand-in for lop. ``update`` runs the real replacement from inside its own
#: environment and then imports a module it had not needed yet.
_APP = """
import json, os, subprocess, sys
VERSION = "@"

def main():
    from importlib import metadata
    sys.path.append(os.environ["LOP_CHECKOUT"])
    from local_operator.windows_install import release_launcher
    metadata.version("local-operator")  # opens lop.exe, as an import in the real one may
    release_launcher()  # what cli.main does first
    metadata.version("local-operator")
    if sys.argv[1] == "version":
        print(VERSION)
    elif sys.argv[1] == "wait":
        print("ready", flush=True)
        sys.stdin.read()
    elif sys.argv[1] == "update":
        update(json.loads(sys.argv[2]))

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
        return subprocess.run(argv, env=env).returncode

    def check(environment):
        if len(calls) > 1 and case["second"] == "unhealthy":
            return "it does not start"
        return "" if (environment / "uv-receipt.toml").is_file() else "no receipt"

    held = open(root / "uv-receipt.toml") if case["second"] == "held" else None
    try:
        windows_install.replace_running_install(
            root, version=case["version"], stable_root=Path(case["stable"]),
            attempts=[[*case["uv"], "local-operator==" + case["version"]]],
            install=install, check=check,
        )
        error = ""
    except install_transaction.InstallTransactionError as exc:
        error = str(exc)
    from lop_app import late
    print(json.dumps({"error": error, "late": late.VERSION, "calls": len(calls)}))
"""


def _wheel(folder: Path, version: str) -> None:
    info = f"local_operator-{version}.dist-info"
    files = {
        "lop_app/__init__.py": _APP.replace("@", version),
        "lop_app/late.py": f'VERSION = "{version}"\n',
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\nlop = lop_app:main\n",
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

    def __init__(self, base: Path) -> None:
        self.tools, self.bin, self.stable = base / "tools", base / "bin", base / "stable"
        self.root = self.tools / "local-operator"
        wheels = base / "wheels"
        wheels.mkdir()
        for version in ("1", "2"):
            _wheel(wheels, version)
        self.env = {
            **os.environ,
            "UV_TOOL_DIR": str(self.tools),
            "UV_TOOL_BIN_DIR": str(self.bin),
            "UV_CACHE_DIR": str(base / "cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LOP_CHECKOUT": str(CHECKOUT),
        }
        self.uv = ["uv", "tool", "install", "--force", "--offline", "--no-index"]
        self.uv += ["--python", sys.executable, "--find-links", str(wheels)]
        subprocess.run([*self.uv, "local-operator==1"], env=self.env, check=True)
        self.lop = self.bin / ("lop.exe" if WINDOWS else "lop")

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

    def files(self) -> dict[str, bytes]:
        found = {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        return {**found, "lop": self.lop.read_bytes()}


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    return Machine(tmp_path)


@needs_uv
def test_a_running_lop_replaces_itself(machine: Machine) -> None:
    outcome = machine.update()
    assert outcome["error"] == ""
    assert machine.run("version") == "2"
    # The process that did it still runs the old code, so it must finish on the old code.
    assert outcome["late"] == "1"


@needs_uv
def test_other_running_copies_do_not_stop_it(machine: Machine) -> None:
    """The case that wrecked the install before: something else is running from it."""
    other = subprocess.Popen(
        [str(machine.lop), "wait"], env=machine.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == b"ready"
        assert machine.update()["error"] == ""
        assert other.poll() is None
        assert machine.run("version") == "2"
    finally:
        other.communicate(b"", timeout=30)
    # The first update's files are gone once nothing runs them, so they cannot pile up.
    assert machine.update()["error"] == ""
    assert len(list((machine.stable / windows_install.WORK_DIRNAME).iterdir())) == 1


@needs_uv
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
    assert machine.run("version") == "1"
    assert machine.files() == before
    assert outcome["calls"] == calls and outcome["late"] == "1"
    # The way out has to be complete: what to close, and exactly what to type.
    assert "Close every lop window and background service" in outcome["error"]
    assert windows_install.manual_command(case.get("version", "2")) in outcome["error"]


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
