"""Phase 13A tests: fast CLI version/QoS, slim refresh, parallel rollover, and fast install."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli, procname, services
from local_operator import update as update_mod
from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.server import registry as serve_registry
from local_operator.server import serve_qos
from local_operator.server.reload import RELOAD_SIGNAL

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1(a). Fast-path ``--version`` / ``-V``
# ---------------------------------------------------------------------------


def test_version_fast_path_matches_installed_version_without_importing_update() -> None:
    """``lop --version`` prints ``v<version>``, exits 0, without importing ``update``."""
    expected = f"v{update_mod.installed_version()}"
    probe = (
        "import json, sys\n"
        "sys.argv = ['lop', '--version']\n"
        "from local_operator import cli\n"
        "def _boom():\n"
        "    raise AssertionError('build_cli_parser must not run on --version fast path')\n"
        "cli.build_cli_parser = _boom\n"
        "code = None\n"
        "try:\n"
        "    cli.main()\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "print('META:' + json.dumps({\n"
        "    'code': code,\n"
        "    'has_update': 'local_operator.update' in sys.modules,\n"
        "    'has_httpx': 'httpx' in sys.modules,\n"
        "    'has_pydantic': 'pydantic' in sys.modules,\n"
        "    'has_asyncio': 'asyncio' in sys.modules,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = proc.stdout.strip().splitlines()
    assert lines[0] == expected
    meta = json.loads(lines[-1].removeprefix("META:"))
    assert meta == {
        "code": 0,
        "has_update": False,
        "has_httpx": False,
        "has_pydantic": False,
        "has_asyncio": False,
    }


def test_version_fast_path_honours_loaded_update_and_cli_module_entry() -> None:
    """Subprocess ``-m local_operator.cli --version`` exits 0; unregistered ``-V`` exits 2."""
    expected = f"v{update_mod.installed_version()}"
    proc = subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "--version"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == expected

    # Unregistered ``-V`` is not fast-pathed and matches ``build_cli_parser()`` (exit 2).
    proc_short = subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "-V"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc_short.returncode == 2


def test_version_fast_path_with_extra_flags_falls_through_to_parser(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``lop --debug --version`` bypasses the bare fast path and uses ``build_cli_parser``."""
    monkeypatch.setattr(sys, "argv", ["lop", "--debug", "--version"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip() == f"v{update_mod.installed_version()}"


# ---------------------------------------------------------------------------
# 1(b). Early macOS QoS boost for ``lop serve``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "argv", "expected"),
    [
        ("darwin", ["serve"], True),
        ("darwin", ["serve", "--port", "1111"], True),
        ("darwin", ["--debug", "serve", "--host", "127.0.0.1"], True),
        ("darwin", ["serve", "--reload"], False),
        ("darwin", ["serve", "--install-service"], False),
        ("darwin", ["serve", "--help"], False),
        ("darwin", ["serve", "-h"], False),
        ("darwin", ["mobile", "serve"], False),
        ("darwin", ["wake", "serve"], False),
        ("darwin", ["--agent", "serve"], False),
        ("darwin", ["--version"], False),
        ("darwin", [], False),
        ("linux", ["serve"], False),
    ],
)
def test_should_prioritize_serve_early_predicate(
    monkeypatch: pytest.MonkeyPatch, platform: str, argv: list[str], expected: bool
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    assert cli._should_prioritize_serve_early(argv) is expected


def test_main_prioritizes_serve_loop_before_logging_and_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS ``lop serve``, QoS boost fires BEFORE logging setup and ``_parse_argv``."""
    events: list[str] = []

    class _StopAfterParse(BaseException):
        pass

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "argv", ["lop", "serve", "--port", "1111"])
    monkeypatch.setattr(
        serve_qos, "prioritize_serve_loop", lambda: events.append("prioritize") or True
    )
    monkeypatch.setattr(cli, "configure_cli_logging", lambda: events.append("logging"))

    def fake_parse(argv: Any) -> Any:
        events.append("parse")
        raise _StopAfterParse()

    monkeypatch.setattr(cli, "_parse_argv", fake_parse)
    with pytest.raises(_StopAfterParse):
        cli.main()
    assert events == ["prioritize", "logging", "parse"]


def test_main_does_not_prioritize_non_serve_or_reload_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lop serve --reload`` and ``lop mobile serve`` skip the early QoS boost."""
    called: list[str] = []

    class _StopAfterParse(BaseException):
        pass

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "prioritize_serve_loop", lambda: called.append("hit") or True)
    monkeypatch.setattr(cli, "configure_cli_logging", lambda: None)
    monkeypatch.setattr(cli, "_parse_argv", lambda _argv: (_ for _ in ()).throw(_StopAfterParse()))

    for argv in (["lop", "serve", "--reload"], ["lop", "mobile", "serve"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(_StopAfterParse):
            cli.main()
    assert called == []


def test_prioritize_serve_loop_does_not_import_fastapi_pydantic_or_desktop() -> None:
    """MAJOR-1: early QoS elevation must stay stdlib-only before FastAPI/Pydantic imports."""
    probe = (
        "import json, sys\n"
        "from local_operator.server import serve_qos\n"
        "serve_qos.prioritize_serve_loop()\n"
        "print('META:' + json.dumps({\n"
        "    'fastapi': 'fastapi' in sys.modules,\n"
        "    'pydantic': 'pydantic' in sys.modules,\n"
        "    'starlette': 'starlette' in sys.modules,\n"
        "    'desktop': 'local_operator.server.desktop' in sys.modules,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    meta = json.loads(proc.stdout.strip().splitlines()[-1].removeprefix("META:"))
    assert meta == {"fastapi": False, "pydantic": False, "starlette": False, "desktop": False}

    # Same guarantee through cli.main() on an early-QoS serve invocation.
    cli_probe = (
        "import json, sys\n"
        "sys.argv = ['lop', 'serve', '--bogus-flag']\n"
        "from local_operator import cli\n"
        "code = None\n"
        "try:\n"
        "    cli.main()\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "print('META:' + json.dumps({\n"
        "    'code': code,\n"
        "    'fastapi': 'fastapi' in sys.modules,\n"
        "    'pydantic': 'pydantic' in sys.modules,\n"
        "    'starlette': 'starlette' in sys.modules,\n"
        "    'desktop': 'local_operator.server.desktop' in sys.modules,\n"
        "}))\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", cli_probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc2.returncode == 0, proc2.stderr[-2000:]
    meta2 = json.loads(proc2.stdout.strip().splitlines()[-1].removeprefix("META:"))
    assert meta2 == {
        "code": 2,
        "fastapi": False,
        "pydantic": False,
        "starlette": False,
        "desktop": False,
    }


# ---------------------------------------------------------------------------
# 2. Strip bytecode overrides + slim refresh entrypoint + resilient deadline
# ---------------------------------------------------------------------------


def test_refresh_child_env_strips_bytecode_overrides_for_generation_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", "/tmp/electron-pycache")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    gen_exe = "/Users/example/.local/share/lop/generations/g1/tools/local-operator/bin/python3"

    env = update_mod._refresh_child_env(60.0, executable=gen_exe)
    assert "PYTHONPYCACHEPREFIX" not in env
    assert "PYTHONDONTWRITEBYTECODE" not in env
    # Parent process environment stays untouched.
    assert os.environ["PYTHONPYCACHEPREFIX"] == "/tmp/electron-pycache"
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"

    # Read-only .app bundle executables keep the bytecode overrides.
    app_exe = "/Applications/Local Operator.app/Contents/Resources/python/bin/python3"
    app_env = update_mod._refresh_child_env(60.0, executable=app_exe)
    assert app_env["PYTHONPYCACHEPREFIX"] == "/tmp/electron-pycache"
    assert app_env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_generation_env_strips_both_pycache_and_dont_write_bytecode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", "/tmp/shared-pycache")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    env = update_mod._generation_env(tmp_path / "gen-1")
    assert "PYTHONPYCACHEPREFIX" not in env
    assert "PYTHONDONTWRITEBYTECODE" not in env
    assert env["UV_COMPILE_BYTECODE"] == "1"


def test_start_watched_worker_strips_bytecode_overrides_for_non_app_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", "/tmp/electron-pycache")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    seen_env: list[dict[str, str]] = []

    class _FakeProc:
        pid = 99999

    def fake_popen(argv: Any, **kwargs: Any) -> _FakeProc:
        seen_env.append(dict(kwargs["env"]))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    update_mod._start_watched_worker(
        unit="serve",
        argv=["python3", "-m", "local_operator.services", "--retry-serve-move"],
        executable="/Users/example/.local/share/lop/generations/g1/bin/python3",
        bound_s=30.0,
        runs_root=tmp_path,
    )
    assert len(seen_env) == 1
    assert "PYTHONPYCACHEPREFIX" not in seen_env[0]
    assert "PYTHONDONTWRITEBYTECODE" not in seen_env[0]


def test_rung2_generation_spawn_from_app_bundle_parent_strips_bytecode_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-3: rung-2 ``executable=None`` uses ``argv[0]``, never the ``.app`` parent's exe."""
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", "/tmp/electron-pycache")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(
        sys,
        "executable",
        "/Applications/Local Operator.app/Contents/Resources/python/bin/python3",
    )
    gen_python = "/Users/example/.local/share/lop/generations/g1/tools/local-operator/bin/python3"

    # Rung-2 generation child: executable=None, argv[0]=gen_python -> MUST strip both vars.
    env = update_mod._refresh_child_env(
        60.0,
        executable=None,
        argv=[gen_python, SAFE_PATH_FLAG, "-m", "local_operator.update", "--refresh-mobile"],
    )
    assert "PYTHONPYCACHEPREFIX" not in env
    assert "PYTHONDONTWRITEBYTECODE" not in env

    # Rung-2 .app child: executable=None, argv[0]=.app python -> MUST preserve both vars.
    app_env = update_mod._refresh_child_env(
        60.0,
        executable=None,
        argv=[sys.executable, SAFE_PATH_FLAG, "-m", "local_operator.update", "--refresh-mobile"],
    )
    assert app_env["PYTHONPYCACHEPREFIX"] == "/tmp/electron-pycache"
    assert app_env["PYTHONDONTWRITEBYTECODE"] == "1"

    # Same behavior inside _start_watched_worker for rung-2 (executable=None).
    seen_env: list[dict[str, str]] = []

    class _FakeProc:
        pid = 99998

    monkeypatch.setattr(
        subprocess, "Popen", lambda _argv, **kw: seen_env.append(dict(kw["env"])) or _FakeProc()
    )
    update_mod._start_watched_worker(
        unit="serve",
        argv=[gen_python, SAFE_PATH_FLAG, "-m", "local_operator.services", "--retry-serve-move"],
        executable=None,
        bound_s=30.0,
        runs_root=tmp_path,
    )
    assert len(seen_env) == 1
    assert "PYTHONPYCACHEPREFIX" not in seen_env[0]
    assert "PYTHONDONTWRITEBYTECODE" not in seen_env[0]


def test_refresh_invocations_fall_back_to_cli_for_pre_phase13a_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2: an older target generation without ``update.__main__`` uses ``cli.py``."""
    old_root = tmp_path / "gen-old" / "tools" / "local-operator"
    old_python = old_root / "bin" / "python3"
    old_python.parent.mkdir(parents=True)
    old_python.write_text("#!/bin/sh\n", encoding="utf-8")
    old_update = old_root / "lib" / "python3.14" / "site-packages" / "local_operator" / "update.py"
    old_update.parent.mkdir(parents=True)
    old_update.write_text("def update_command():\n    return 0\n", encoding="utf-8")

    monkeypatch.setattr(update_mod, "current_interpreter", lambda: old_python)
    monkeypatch.setattr(update_mod, "current_install_root", lambda: old_root)
    monkeypatch.setattr(
        procname, "spawn_identity_for_interpreter", lambda _label, interp: (interp, None)
    )

    m_inv = update_mod._mobile_restart_invocation()
    d_inv = update_mod._daemon_refresh_invocation()
    assert m_inv is not None and d_inv is not None
    assert m_inv[0][1:] == [
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.cli",
        "update",
        "--refresh-mobile",
    ]
    assert d_inv[0][1:] == [
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.cli",
        "update",
        "--refresh-daemons",
        "--services-only",
    ]

    # Once the target generation's update.py exposes __main__ + _main, slim entry is selected.
    old_update.write_text(
        'def _main(argv=None):\n    return 0\nif __name__ == "__main__":\n    _main()\n',
        encoding="utf-8",
    )
    m_new = update_mod._mobile_restart_invocation()
    d_new = update_mod._daemon_refresh_invocation()
    assert m_new is not None and d_new is not None
    assert m_new[0][1:] == [SAFE_PATH_FLAG, "-m", "local_operator.update", "--refresh-mobile"]
    assert d_new[0][1:] == [
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.update",
        "--refresh-daemons",
        "--services-only",
    ]


def test_slim_refresh_invocations_and_module_entrypoint() -> None:
    """Refresh children invoke ``-P -m local_operator.update`` directly, never ``cli.py``."""
    daemons_inv = update_mod._daemon_refresh_invocation()
    mobile_inv = update_mod._mobile_restart_invocation()
    assert daemons_inv is not None and mobile_inv is not None
    d_argv, _ = daemons_inv
    m_argv, _ = mobile_inv
    assert d_argv[1:] == [
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.update",
        "--refresh-daemons",
        "--services-only",
    ]
    assert m_argv[1:] == [
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.update",
        "--refresh-mobile",
    ]
    assert d_argv[0].endswith(procname.LABEL_DAEMONS_REFRESH) or os.path.basename(d_argv[0]) in {
        procname.BRAND,
        os.path.basename(sys.executable),
    }

    # Real subprocess check: running `-m local_operator.update --refresh-daemons --services-only`
    # works directly from the slim module entry and NEVER imports `local_operator.cli`.
    probe = (
        "import json, sys\n"
        "from local_operator import update\n"
        "rc = update._main(['--refresh-daemons', '--services-only'])\n"
        "print('META:' + json.dumps({'rc': rc, 'has_cli': 'local_operator.cli' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, SAFE_PATH_FLAG, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    meta = json.loads(proc.stdout.strip().splitlines()[-1].removeprefix("META:"))
    assert meta == {"rc": 0, "has_cli": False}


def test_stage_deadline_is_resilient_under_load() -> None:
    assert update_mod._STAGE_DEADLINE_S >= 75.0
    assert update_mod._MOBILE_RESTART_TIMEOUT_S >= 60.0
    assert update_mod._DAEMON_REFRESH_TIMEOUT_S >= 60.0


# ---------------------------------------------------------------------------
# 3(a). Concurrent ``serve`` rollover + supervised daemon refresh
# ---------------------------------------------------------------------------


def test_restart_services_runs_supervised_and_serve_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both halves meet at a barrier — sequential execution would deadlock."""
    daemons_entered = threading.Event()
    serve_entered = threading.Event()
    release_daemons = threading.Event()

    def fake_daemons() -> list[update_mod.DaemonRefresh]:
        daemons_entered.set()
        assert serve_entered.wait(timeout=5.0), "serve rollover waited on supervised refresh!"
        # Finish AFTER serve to also verify output list ordering remains [daemons..., serve...].
        assert release_daemons.wait(timeout=5.0)
        return [
            update_mod.DaemonRefresh(
                "service daemons",
                lines=("tunnel refreshed",),
                statuses=(update_mod.DaemonStatus("tunnel", "refreshed"),),
            )
        ]

    def fake_serve(**kwargs: Any) -> list[services.ServiceRefresh]:
        serve_entered.set()
        assert daemons_entered.wait(timeout=5.0), "supervised refresh did not start concurrently!"
        release_daemons.set()
        return [services.ServiceRefresh("serve pid 42", lines=("serve pid 42 moved",))]

    monkeypatch.setattr(update_mod, "refresh_daemons_after_upgrade", fake_daemons)
    monkeypatch.setattr(services, "reload_serve_daemons", fake_serve)

    refreshes = services.restart_services(rolling=True)
    assert [r.name for r in refreshes] == ["service daemons", "serve pid 42"]
    assert refreshes[0].statuses == (update_mod.DaemonStatus("tunnel", "refreshed"),)
    assert refreshes[1].lines == ("serve pid 42 moved",)


def test_restart_services_isolates_supervised_exception_from_concurrent_serve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        update_mod,
        "refresh_daemons_after_upgrade",
        lambda: (_ for _ in ()).throw(RuntimeError("launchctl wedged")),
    )
    monkeypatch.setattr(
        services,
        "reload_serve_daemons",
        lambda **_kw: [services.ServiceRefresh("serve pid 99", lines=("moved",))],
    )
    refreshes = services.restart_services()
    assert refreshes[0].name == "service daemons"
    assert refreshes[0].warnings
    assert refreshes[1].name == "serve pid 99"
    assert refreshes[1].lines == ("moved",)


# ---------------------------------------------------------------------------
# 3(b). Adaptive single re-signal in ``_await_relocations``
# ---------------------------------------------------------------------------


def _serve_record(
    pid: int = 4242, instance_id: str = "inst-old", version: str = "0.136.22"
) -> serve_registry.ServeRecord:
    return serve_registry.ServeRecord(
        pid=pid,
        host="127.0.0.1",
        port=1111,
        instance_id=instance_id,
        version=version,
        source_ref="",
        prefix="/opt/gen/old/tools/local-operator",
        install_kind="uv-tool",
        desktop=True,
        reloadable=True,
    )


def test_reload_serve_resignals_once_after_drain_budget_and_recovers_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a drain blocker refuses SIGUSR1 #1, one retry at 12 s moves serve without waiting 45 s."""
    monkeypatch.setattr(
        "local_operator.update.disk_build",
        lambda *_a, **_k: update_mod.BuildStamp(version="0.136.23", source_ref=""),
    )
    monkeypatch.setattr(
        "local_operator.update.current_interpreter",
        lambda: Path("/opt/gen/new/bin/python3"),
    )
    old = _serve_record(pid=4242, instance_id="inst-old", version="0.136.22")
    new = _serve_record(pid=4242, instance_id="inst-new", version="0.136.23")
    now = [0.0]
    kills: list[tuple[float, int, int]] = []
    probes: list[float] = []
    retried: list[Any] = []

    def scan() -> list[Any]:
        # First SIGUSR1 was transiently refused; second SIGUSR1 succeeds after 1 s.
        if len(kills) >= 2 and now[0] >= kills[1][0] + 1.0:
            return [new]
        return [old]

    def kill(pid: int, sig: int) -> None:
        kills.append((now[0], pid, sig))

    def probe(record: Any) -> str | None:
        probes.append(now[0])
        return None

    def sleep(dt: float) -> None:
        now[0] += dt

    out = services.reload_serve_daemons(
        wait_s=45.0,
        sleep=sleep,
        scan=scan,
        kill=kill,
        probe=probe,
        monotonic=lambda: now[0],
        schedule_retry=lambda **kw: retried.append(kw) or True,
    )
    assert len(kills) == 2
    assert kills[0] == (0.0, 4242, RELOAD_SIGNAL)
    assert kills[1][1:] == (4242, RELOAD_SIGNAL)
    assert kills[1][0] >= services.RELOAD_RESIGNAL_AFTER_S
    # Recovered around ~13 s rather than burning all 45 s.
    assert now[0] < 20.0
    assert len(probes) == 2
    assert retried == []
    assert any("is now serving 0.136.23" in line for r in out for line in r.lines)
    assert not [w for r in out for w in r.warnings]


def test_reload_serve_resignal_respects_identity_guard_and_at_most_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never re-signal an unproven PID and never send more than ONE retry across the wait."""
    monkeypatch.setattr(
        "local_operator.update.disk_build",
        lambda *_a, **_k: update_mod.BuildStamp(version="0.136.23", source_ref=""),
    )
    monkeypatch.setattr(
        "local_operator.update.current_interpreter",
        lambda: Path("/opt/gen/new/bin/python3"),
    )
    old = _serve_record(pid=4242, instance_id="inst-old", version="0.136.22")

    # Case 1: probe fails on retry (e.g. recycled PID or mid-execve) -> NO second signal.
    now = [0.0]
    kills: list[tuple[int, int]] = []
    probe_calls = [0]

    def probe_reject_second(_record: Any) -> str | None:
        probe_calls[0] += 1
        return None if probe_calls[0] == 1 else "instance mismatch"

    services.reload_serve_daemons(
        wait_s=20.0,
        sleep=lambda dt: now.__setitem__(0, now[0] + dt),
        scan=lambda: [old],
        kill=lambda pid, sig: kills.append((pid, sig)),
        probe=probe_reject_second,
        monotonic=lambda: now[0],
    )
    assert kills == [(4242, RELOAD_SIGNAL)]
    assert probe_calls[0] == 2

    # Case 2: daemon stays on old instance the entire 45 s -> at most ONE retry signal total.
    now2 = [0.0]
    kills2: list[tuple[int, int]] = []
    services.reload_serve_daemons(
        wait_s=45.0,
        sleep=lambda dt: now2.__setitem__(0, now2[0] + dt),
        scan=lambda: [old],
        kill=lambda pid, sig: kills2.append((pid, sig)),
        probe=lambda _record: None,
        monotonic=lambda: now2[0],
    )
    assert kills2 == [(4242, RELOAD_SIGNAL), (4242, RELOAD_SIGNAL)]


# ---------------------------------------------------------------------------
# 4(a). Deduplicated PyPI HTTP fetches
# ---------------------------------------------------------------------------


def _fake_wheel_entry(ver: str, digest: str) -> dict[str, Any]:
    return {
        "filename": f"local_operator-{ver}-py3-none-any.whl",
        "packagetype": "bdist_wheel",
        "url": f"https://files.pythonhosted.org/packages/local_operator-{ver}-py3-none-any.whl",
        "digests": {"sha256": digest},
        "yanked": False,
    }


def _fake_pypi_project_payload(ver: str, digest: str) -> dict[str, Any]:
    wheel = _fake_wheel_entry(ver, digest)
    return {
        "info": {"version": ver, "yanked": False},
        "urls": [wheel],
        "releases": {ver: [wheel]},
    }


def test_pypi_fetches_are_deduplicated_across_check_install_and_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One ``lop update`` reuses ``PublicationEvidence`` from ``check_latest`` and avoids
    redundant ``/<ver>/json`` fetches while still re-confirming publication at promotion."""
    digest = hashlib.sha256(b"wheel-bytes").hexdigest()
    payload = _fake_pypi_project_payload("0.136.99", digest)
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", False)
    monkeypatch.setattr(update_mod, "installed_version", lambda: "0.136.23")
    monkeypatch.setattr(update_mod, "_cache_path", lambda _dir=None: tmp_path / "cache.json")

    fetch_read_calls: list[int] = []
    release_doc_calls: list[str] = []

    def fake_fetch_read(*, client: Any | None = None) -> update_mod._PypiRead:
        fetch_read_calls.append(1)
        return update_mod._PypiRead(
            version="0.136.99",
            answered=True,
            named_version="0.136.99",
            provenance=update_mod.DiscoveryProvenance(
                source="live",
                live_attempted=True,
                selected_version="0.136.99",
                named_version="0.136.99",
                readiness="ready",
            ),
            document=payload,
        )

    monkeypatch.setattr(update_mod, "_fetch_pypi_read", fake_fetch_read)
    monkeypatch.setattr(
        update_mod,
        "_pypi_release_document",
        lambda ver, **_kw: release_doc_calls.append(ver) or (payload, ""),
    )

    # 1. check_latest(force=True) extracts live PublicationEvidence from the same read.
    checked = update_mod.check_latest(force=True, cache_dir=tmp_path)
    assert checked.latest == "0.136.99"
    assert checked.publication_evidence is not None
    assert checked.publication_evidence.digest == digest
    assert len(fetch_read_calls) == 1
    assert release_doc_calls == []

    # 2. _fresh_publication(target, "latest") extracts evidence directly from _fetch_pypi_read's
    # live document without making a redundant _pypi_release_document HTTP GET.
    evidence = update_mod._fresh_publication("0.136.99", "latest")
    assert evidence is not None
    assert evidence.digest == digest
    assert len(fetch_read_calls) == 2
    assert release_doc_calls == []

    # 3. install_into_generation reuses unexpired `publication` instead of calling
    # `_fresh_publication` pre-build, while still re-confirming at promotion.
    stable = tmp_path / "stable"
    gens = stable / "generations"
    monkeypatch.setattr(update_mod, "stable_root", lambda: stable)
    monkeypatch.setattr(update_mod, "generations_dir", lambda: gens)
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
    monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _gen: None)
    monkeypatch.setattr(update_mod, "_verify_signed_candidate", lambda _gen, _mode: None)
    monkeypatch.setattr(update_mod, "_verify_candidate_origin", lambda _gen, _built: None)
    monkeypatch.setattr(update_mod, "_publish_team_runtime", lambda _gen, **_kw: None)
    monkeypatch.setattr(update_mod, "write_stable_launchers", lambda *_a, **_k: ([], []))
    monkeypatch.setattr(
        update_mod,
        "_download_candidate_artifact",
        lambda gen, built: (
            (gen / "artifact").mkdir(parents=True, exist_ok=True)
            or (gen / "artifact" / built.artifact).write_bytes(b"wheel-bytes")
            and (gen / "artifact" / built.artifact)
        ),
    )

    def fake_runner(_argv: list[str], env: dict[str, str]) -> int:
        root = Path(env["UV_TOOL_DIR"]) / "local-operator"
        dist = root / "lib" / "python3.14" / "site-packages" / "local_operator-0.136.99.dist-info"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: local-operator\nVersion: 0.136.99\n",
            encoding="utf-8",
        )
        bin_dir = Path(env["UV_TOOL_BIN_DIR"])
        bin_dir.mkdir(parents=True, exist_ok=True)
        (root / "bin").mkdir(parents=True, exist_ok=True)
        (root / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
        return 0

    fetch_read_calls.clear()
    release_doc_calls.clear()
    # Passing valid `publication` from `check_latest` means 0 pre-build PyPI reads + 1
    # promotion re-confirm read = 1 total inside install_into_generation (2 total for
    # check_latest + install_into_generation), and 0 redundant release-doc GETs!
    update_mod.install_into_generation(
        version="0.136.99",
        target_mode="latest",
        runner=fake_runner,
        publication=checked.publication_evidence,
    )
    assert len(fetch_read_calls) == 1
    assert release_doc_calls == []


def test_expired_publication_evidence_falls_back_to_fresh_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expired ``publication`` is never trusted — falls back to ``_fresh_publication``."""
    expired = update_mod.PublicationEvidence(
        "0.136.99",
        "latest",
        "local_operator-0.136.99-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/x.whl",
        "a" * 64,
        time.monotonic() - 1.0,
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)

    def stop_at_publish(target: str, mode: str) -> None:
        calls.append((target, mode))
        raise update_mod.UpdateError("refetched")

    monkeypatch.setattr(update_mod, "_fresh_publication", stop_at_publish)
    with pytest.raises(update_mod.UpdateError, match="refetched"):
        update_mod.install_into_generation(
            version="0.136.99", target_mode="latest", publication=expired
        )
    assert calls == [("0.136.99", "latest")]


@pytest.mark.parametrize(
    ("artifact", "url", "digest"),
    [
        ("../evil.whl", "https://files.pythonhosted.org/packages/x.whl", "a" * 64),
        ("x.whl", "http://127.0.0.1:9/evil.whl", "a" * 64),
        ("x.whl", "https://evil.example/x.whl", "a" * 64),
        ("x.whl", "https://files.pythonhosted.org/packages/x.whl", "not-a-sha256"),
    ],
)
def test_invalid_publication_evidence_is_rejected_fail_closed(
    monkeypatch: pytest.MonkeyPatch, artifact: str, url: str, digest: str
) -> None:
    """MINOR-2: forged/malformed ``PublicationEvidence`` never bypasses ``_fresh_publication``."""
    forged = update_mod.PublicationEvidence(
        "0.136.99",
        "latest",
        artifact,
        url,
        digest,
        time.monotonic() + 60.0,
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)

    def stop_at_publish(target: str, mode: str) -> None:
        calls.append((target, mode))
        raise update_mod.UpdateError("refetched-invalid")

    monkeypatch.setattr(update_mod, "_fresh_publication", stop_at_publish)
    with pytest.raises(update_mod.UpdateError, match="refetched-invalid"):
        update_mod.install_into_generation(
            version="0.136.99", target_mode="latest", publication=forged
        )
    assert calls == [("0.136.99", "latest")]


# ---------------------------------------------------------------------------
# 4(b). Deferred ``reclaim_after_promotion`` until AFTER services rollover
# ---------------------------------------------------------------------------


def test_update_command_defers_reclaim_until_after_services_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """PyPI ``lop update`` rolls over services + ``lop serve`` BEFORE deleting old generations."""
    events: list[Any] = []
    promoted = tmp_path / "gen-new"
    previous = tmp_path / "gen-old"

    monkeypatch.setattr(
        update_mod,
        "check_latest",
        lambda **_kw: update_mod.VersionCheck(
            installed="0.136.22",
            latest="0.136.23",
            behind=True,
            provenance=update_mod.DiscoveryProvenance(
                source="live",
                live_attempted=True,
                selected_version="0.136.23",
                named_version="0.136.23",
                readiness="ready",
            ),
        ),
    )
    monkeypatch.setattr(update_mod, "install_kind", lambda **_kw: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
    monkeypatch.setattr(update_mod, "previous_generation_for_reclaim", lambda: previous)
    monkeypatch.setattr(update_mod, "_print_current_generation", lambda: events.append("current"))
    monkeypatch.setattr(update_mod, "_roll_after_update", lambda **_kw: events.append("roll"))

    def fake_install(_source: Any = None, **_kw: Any) -> Path:
        events.append("install")
        return promoted

    monkeypatch.setattr(update_mod, "install_into_generation", fake_install)
    monkeypatch.setattr(
        update_mod,
        "_run_services_tail",
        lambda **_kw: events.append("services") or update_mod.StageReport(),
    )
    monkeypatch.setattr(
        update_mod,
        "reclaim_after_promotion",
        lambda gen, *, previous=None, on_prune=None: events.append(("reclaim", gen, previous)),
    )
    monkeypatch.setattr(update_mod, "_emit_update_report", lambda **_kw: events.append("report"))

    assert update_mod.update_command(check=False) == 0
    capsys.readouterr()
    assert events == [
        "install",
        "current",
        "services",
        ("reclaim", promoted, previous),
        "roll",
        "report",
    ]


def test_generation_upgrade_defers_reclaim_until_after_services_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snapshot / controller tail also runs ``reclaim_after_promotion`` AFTER services rollover."""
    events: list[Any] = []
    promoted = tmp_path / "gen-new"
    previous = tmp_path / "gen-old"

    monkeypatch.setattr(update_mod, "_print_current_generation", lambda: events.append("current"))
    monkeypatch.setattr(
        update_mod,
        "_run_services_tail",
        lambda **_kw: events.append("services") or update_mod.StageReport(),
    )
    monkeypatch.setattr(
        update_mod,
        "reclaim_after_promotion",
        lambda gen, *, previous=None, on_prune=None: events.append(("reclaim", gen, previous)),
    )
    monkeypatch.setattr(update_mod, "_roll_after_update", lambda **_kw: events.append("roll"))
    monkeypatch.setattr(update_mod, "_emit_update_report", lambda **_kw: events.append("report"))

    assert (
        update_mod._generation_upgrade(
            0,
            install_version="0.136.23",
            target="0.136.23",
            roll=False,
            before_version="0.136.22",
            via="snapshot",
            promoted_generation=promoted,
            previous_generation=previous,
        )
        == 0
    )
    assert events == [
        "current",
        "services",
        ("reclaim", promoted, previous),
        "roll",
        "report",
    ]
