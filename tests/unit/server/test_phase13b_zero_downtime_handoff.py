"""Phase 13B: Zero-downtime ready-successor ``lop serve`` rollover tests.

Pins:
1. Stripping ``PYTHONPYCACHEPREFIX`` / ``PYTHONDONTWRITEBYTECODE`` for targets
   outside macOS ``.app`` bundles (preserving them for in-bundle Pythons and
   venvs whose ``pyvenv.cfg`` base enters an ``.app``).
2. Fail-closed ``.verified`` receipt check skipping redundant ``_smoke`` on the
   in-place ``os.execve`` fallback path.
3. PID-continuity policy (``can_use_ready_successor``): ready-successor handoff
   for standalone / Desktop-adopted daemons, same-PID ``execve`` preserved for
   Desktop-owned ``ChildProcess`` and Linux systemd ``MainPID`` unless opted in.
4. ``service_handoff.ListenerOwner`` loop capture, ready-successor socket
   substitution, and split-brain guard when ``ACK`` fails.
5. Real multi-process TCP zero-downtime rollover hammering ``/health`` and
   ``/v1/capabilities`` continuously at 20 Hz across rollover (including back-to-
   back B -> C handoff and failed-successor rollback): ZERO 503s and ZERO
   connection-refused errors.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI

from local_operator import service_handoff as handoff
from local_operator import services as lop_services
from local_operator import update as lop_update
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.server import app as serve_app_mod
from local_operator.server import desktop
from local_operator.server import registry as serve_registry
from local_operator.server import reload as serve_reload
from local_operator.types import Schedule, ScheduleUnit

POSIX_ONLY = pytest.mark.skipif(
    os.name == "nt" or serve_reload.RELOAD_SIGNAL is None,
    reason="POSIX SCM_RIGHTS and SIGUSR1 required",
)


# ---------------------------------------------------------------------------
# 1. Bytecode-cache env stripping (outside .app) vs preservation (inside .app)
# ---------------------------------------------------------------------------


def test_successor_env_strips_bytecode_vars_for_generation_targets(tmp_path: Path) -> None:
    gen_interp = (
        tmp_path
        / "generations"
        / "20270101T000000Z-0.136.24"
        / "tools"
        / "local-operator"
        / "bin"
        / "python3"
    )
    gen_interp.parent.mkdir(parents=True, exist_ok=True)
    gen_interp.write_text("#!/bin/sh\n", encoding="utf-8")
    (gen_interp.parent.parent / "pyvenv.cfg").write_text(
        f"home = {tmp_path / 'python' / 'bin'}\n", encoding="utf-8"
    )

    base = {
        "PATH": "/usr/bin:/bin",
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "cfg"),
        "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache"),
        "PYTHONDONTWRITEBYTECODE": "1",
        serve_reload.HANDOFF_TOKEN_ENV: "stale-token",
        serve_reload.HANDOFF_SOCKET_ENV: "/tmp/stale.sock",
    }
    cleaned = serve_reload.successor_env(gen_interp, base=base)
    assert "PYTHONPYCACHEPREFIX" not in cleaned
    assert "PYTHONDONTWRITEBYTECODE" not in cleaned
    assert serve_reload.HANDOFF_TOKEN_ENV not in cleaned
    assert serve_reload.HANDOFF_SOCKET_ENV not in cleaned
    assert cleaned["PATH"] == "/usr/bin:/bin"
    assert cleaned["LOCAL_OPERATOR_CONFIG_DIR"] == str(tmp_path / "cfg")


def test_successor_env_preserves_bytecode_vars_inside_app_bundle(tmp_path: Path) -> None:
    # Direct path inside a macOS .app bundle
    in_bundle = Path("/Applications/Local Operator.app/Contents/Resources/python/bin/python3")
    base = {
        "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert serve_reload.is_inside_app_bundle(in_bundle) is True
    preserved = serve_reload.successor_env(in_bundle, base=base)
    assert preserved["PYTHONPYCACHEPREFIX"] == str(tmp_path / "pycache")
    assert preserved["PYTHONDONTWRITEBYTECODE"] == "1"

    # Venv outside .app whose pyvenv.cfg base interpreter lives inside .app
    venv_interp = tmp_path / "managed-venv" / "bin" / "python3"
    venv_interp.parent.mkdir(parents=True, exist_ok=True)
    venv_interp.write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_interp.parent.parent / "pyvenv.cfg").write_text(
        "home = /Applications/Local Operator.app/Contents/Resources/python_aarch64/bin\n",
        encoding="utf-8",
    )
    assert serve_reload.is_inside_app_bundle(venv_interp) is True
    preserved_venv = serve_reload.successor_env(venv_interp, base=base)
    assert preserved_venv["PYTHONPYCACHEPREFIX"] == str(tmp_path / "pycache")
    assert preserved_venv["PYTHONDONTWRITEBYTECODE"] == "1"

    # Symlink outside .app targeting a file inside an .app directory
    fake_app_python = (
        tmp_path / "Fake.app" / "Contents" / "Resources" / "python" / "bin" / "python3"
    )
    fake_app_python.parent.mkdir(parents=True, exist_ok=True)
    fake_app_python.write_text("#!/bin/sh\n", encoding="utf-8")
    link = tmp_path / "outside" / "bin" / "python3"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(fake_app_python)
    assert serve_reload.is_inside_app_bundle(link) is True


def test_exec_and_smoke_strip_bytecode_vars_for_generation_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gen_root = tmp_path / "gen-new" / "tools" / "local-operator"
    interp = gen_root / "bin" / "python3"
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "shared-pycache"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(os, "set_inheritable", lambda _fd, _flag: None)

    exec_env: dict[str, str] = {}
    monkeypatch.setattr(os, "execve", lambda _p, _a, env: exec_env.update(env))
    plan = serve_reload.ReloadPlan(
        interpreter=interp,
        target_root=gen_root,
        loaded_root=tmp_path / "gen-old",
        listener_fd=11,
        host="127.0.0.1",
        port=54321,
    )
    serve_reload._exec(plan)
    assert "PYTHONPYCACHEPREFIX" not in exec_env
    assert "PYTHONDONTWRITEBYTECODE" not in exec_env

    smoke_env: dict[str, str] = {}

    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        smoke_env.update(kwargs.get("env") or {})
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    serve_reload._smoke(interp)
    assert "PYTHONPYCACHEPREFIX" not in smoke_env
    assert "PYTHONDONTWRITEBYTECODE" not in smoke_env


# ---------------------------------------------------------------------------
# 2. Verified health receipt check & fallback execve smoke skip
# ---------------------------------------------------------------------------


def _make_fake_venv(root: Path, *, version: str | None = None) -> Path:
    interp = root / "bin" / "python3"
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interp.chmod(0o755)
    if version is not None:
        dist_info = (
            root / "lib" / "python3.14" / "site-packages" / f"local_operator-{version}.dist-info"
        )
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
            encoding="utf-8",
        )
    return interp


def _valid_verified_receipt(
    root: Path, interp: Path, *, version: str = "0.136.24"
) -> dict[str, Any]:
    return {
        "ok": True,
        "check_server": True,
        "install_root": str(root),
        "interpreter": str(interp),
        "version": version,
        "verified_at": time.time(),
    }


def test_verified_health_receipt_validation_is_fail_closed(tmp_path: Path) -> None:
    gen = tmp_path / "generations" / "20270101T000000Z-0.136.24"
    root = gen / "tools" / "local-operator"
    interp = _make_fake_venv(root, version="0.136.24")
    receipt = root / ".verified"

    assert serve_reload.has_verified_health_receipt(root, interp) is False

    # Valid receipt under immutable generation install root
    valid = _valid_verified_receipt(root, interp, version="0.136.24")
    receipt.write_text(json.dumps(valid), encoding="utf-8")
    assert serve_reload.has_verified_health_receipt(root, interp) is True

    # Fail-closed on bare {"ok": true}, missing/false check_server, missing or
    # mismatched install_root/interpreter/version/verified_at, and corrupt JSON.
    bad_payloads: tuple[str, ...] = (
        json.dumps({"ok": True}),
        json.dumps({**valid, "ok": False}),
        json.dumps({k: v for k, v in valid.items() if k != "check_server"}),
        json.dumps({**valid, "check_server": False}),
        json.dumps({k: v for k, v in valid.items() if k != "install_root"}),
        json.dumps({**valid, "install_root": str(tmp_path / "other")}),
        json.dumps({k: v for k, v in valid.items() if k != "interpreter"}),
        json.dumps({**valid, "interpreter": str(tmp_path / "other-python")}),
        json.dumps({k: v for k, v in valid.items() if k != "version"}),
        json.dumps({**valid, "version": "0.136.99"}),
        json.dumps({k: v for k, v in valid.items() if k != "verified_at"}),
        json.dumps({**valid, "verified_at": True}),
        json.dumps({**valid, "verified_at": time.time() + 3600.0}),
        "{not json",
    )
    for bad in bad_payloads:
        receipt.write_text(bad, encoding="utf-8")
        assert serve_reload.has_verified_health_receipt(root, interp) is False, f"accepted {bad}"

    # Stale receipt mtime (older than interpreter) must fail closed
    receipt.write_text(json.dumps(valid), encoding="utf-8")
    stale_time = interp.stat().st_mtime - 60.0
    os.utime(receipt, (stale_time, stale_time))
    assert serve_reload.has_verified_health_receipt(root, interp) is False

    # Generation-level receipt (<generations>/<id>/.verified) accepted when full schema is valid
    receipt.unlink()
    gen_receipt = gen / ".verified"
    gen_receipt.write_text(json.dumps(valid), encoding="utf-8")
    assert serve_reload.has_verified_health_receipt(root, interp) is True

    # Non-generation mutable uv-tool layout (~/.local/share/uv/tools/local-operator)
    # must NEVER trust parent or local .verified receipts.
    uv_root = tmp_path / "uv" / "tools" / "local-operator"
    uv_interp = _make_fake_venv(uv_root, version="0.136.24")
    uv_payload = json.dumps(_valid_verified_receipt(uv_root, uv_interp, version="0.136.24"))
    (uv_root / ".verified").write_text(uv_payload, encoding="utf-8")
    (tmp_path / "uv" / ".verified").write_text(uv_payload, encoding="utf-8")
    assert serve_reload.has_verified_health_receipt(uv_root, uv_interp) is False


def test_inplace_execve_skips_smoke_when_verified_receipt_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gen_root = tmp_path / "generations" / "20270101T000000Z-0.136.24" / "tools" / "local-operator"
    interp = _make_fake_venv(gen_root, version="0.136.24")
    (gen_root / ".verified").write_text(
        json.dumps(_valid_verified_receipt(gen_root, interp, version="0.136.24")),
        encoding="utf-8",
    )

    class _Hub:
        def begin_reload(self) -> None:
            pass

        def end_reload(self) -> None:
            pass

        def reload_blocker(self) -> str | None:
            return None

    app = SimpleNamespace(
        state=SimpleNamespace(
            **{
                serve_reload.LISTENER_FD_ATTR: 11,
                serve_registry.ANNOUNCED_STATE_ATTR: ("127.0.0.1", 51234),
                serve_reload.FENCE_ATTR: True,
                serve_reload.REQUESTS_ATTR: 0,
                "hub_sync": _Hub(),
                "desktop_sessions": None,
            }
        )
    )
    monkeypatch.setattr("local_operator.update.current_interpreter", lambda: interp)
    monkeypatch.setattr("local_operator.update.current_install_root", lambda: gen_root)
    monkeypatch.setattr(
        "local_operator.update.process_install_root", lambda: str(tmp_path / "gen-old")
    )
    monkeypatch.setattr(
        serve_reload, "_smoke", lambda _i: pytest.fail("_smoke should be skipped for verified root")
    )
    exec_called: list[serve_reload.ReloadPlan] = []
    monkeypatch.setattr(serve_reload, "_exec", exec_called.append)

    watch = serve_reload.ReloadWatch(cast(Any, app))
    asyncio.run(watch.perform())
    assert len(exec_called) == 1
    assert exec_called[0].interpreter == interp


# ---------------------------------------------------------------------------
# 3. PID-continuity & ready-successor eligibility policy
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_ready_successor_eligibility_enforces_pid_continuity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    master.bind(("127.0.0.1", 0))
    master.listen(4)
    owner = handoff.ListenerOwner(object(), servers=[object()], listener=master)
    try:
        owner._bind_acceptor_factory(handoff._acceptor_factory(owner.socket, asyncio.Protocol))
        assert owner.can_handoff is True

        app = SimpleNamespace(state=SimpleNamespace(listener_owner=owner))
        monkeypatch.delenv(serve_reload.HANDOFF_MODE_ENV, raising=False)
        monkeypatch.delenv(serve_reload.ALLOW_PID_CHANGE_ENV, raising=False)
        monkeypatch.delenv(desktop.TOKEN_ENV, raising=False)
        monkeypatch.delenv("INVOCATION_ID", raising=False)
        monkeypatch.setattr(desktop, "_SPAWN_BEARER", None)

        # Standalone daemon -> eligible
        eligible, _ = serve_reload.can_use_ready_successor(app)
        assert eligible is True

        # Desktop-owned via adopted spawn bearer -> preserves same PID
        monkeypatch.setattr(desktop, "_SPAWN_BEARER", "desktop-owned-token")
        eligible, reason = serve_reload.can_use_ready_successor(app)
        assert eligible is False
        assert "desktop-owned" in reason

        # Explicit opt-in overrides desktop-owned restriction
        monkeypatch.setenv(serve_reload.ALLOW_PID_CHANGE_ENV, "1")
        eligible, _ = serve_reload.can_use_ready_successor(app)
        assert eligible is True
        monkeypatch.delenv(serve_reload.ALLOW_PID_CHANGE_ENV, raising=False)
        monkeypatch.setattr(desktop, "_SPAWN_BEARER", None)

        # Desktop-owned via launch-private idle update channel -> preserves same PID
        app.state.desktop_idle_update_control = (object(), object())
        eligible, reason = serve_reload.can_use_ready_successor(app)
        assert eligible is False
        assert "desktop-owned" in reason
        del app.state.desktop_idle_update_control

        # Linux systemd unit -> preserves MainPID
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setenv("INVOCATION_ID", "unit-1234")
        eligible, reason = serve_reload.can_use_ready_successor(app)
        assert eligible is False
        assert "systemd" in reason
        monkeypatch.delenv("INVOCATION_ID", raising=False)

        # Explicit execve mode forces fallback
        monkeypatch.setenv(serve_reload.HANDOFF_MODE_ENV, "execve")
        eligible, _ = serve_reload.can_use_ready_successor(app)
        assert eligible is False
        monkeypatch.delenv(serve_reload.HANDOFF_MODE_ENV, raising=False)

        # Without a ListenerOwner -> falls back cleanly
        eligible, _ = serve_reload.can_use_ready_successor(SimpleNamespace(state=SimpleNamespace()))
        assert eligible is False
    finally:
        owner.close_master()
        master.close()


# ---------------------------------------------------------------------------
# 4. service_handoff.ListenerOwner loop attach, substitution & split-brain guard
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_listener_owner_attach_to_loop_captures_substitutes_and_guards_split_brain() -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()

        # Case A: Normal capture on incumbent boot
        incumbent_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        incumbent_sock.bind(("127.0.0.1", 0))
        incumbent_sock.listen(8)
        owner = handoff.ListenerOwner(object(), servers=[], listener=incumbent_sock)
        assert owner.can_handoff is False
        orig_create_server = loop.create_server
        owner.attach_to_loop(loop)
        srv = await loop.create_server(asyncio.Protocol, sock=incumbent_sock)
        try:
            assert loop.create_server == orig_create_server
            assert owner.can_handoff is True
            assert owner.servers == [srv]
        finally:
            srv.close()
            await srv.wait_closed()
            owner.close_master()

        # Case B: Ready-successor substitution swaps ephemeral socket for real listener
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap.bind(("127.0.0.1", 0))
        bootstrap.listen(8)
        bootstrap_port = bootstrap.getsockname()[1]

        real_listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        real_listener.bind(("127.0.0.1", 0))
        real_listener.listen(8)
        real_port = real_listener.getsockname()[1]
        assert real_port != bootstrap_port

        succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)
        succ_owner.adopt_listener(real_listener)
        real_listener.close()

        acked: list[bool] = []
        succ_owner.attach_to_loop(
            loop,
            substitute_master=True,
            target_port=real_port,
            on_serving=lambda: acked.append(True),
        )
        succ_srv = await loop.create_server(asyncio.Protocol, sock=bootstrap)
        try:
            assert acked == [True]
            assert bootstrap.fileno() == -1, "throwaway bootstrap socket must be closed"
            assert succ_srv.sockets and succ_srv.sockets[0].getsockname()[1] == real_port
            assert succ_owner.can_handoff is True
        finally:
            succ_srv.close()
            await succ_srv.wait_closed()
            succ_owner.close_master()

        # Case C: Split-brain guard — if on_serving (ACK) raises, acceptor & master close
        boot2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        boot2.bind(("127.0.0.1", 0))
        boot2.listen(8)
        real2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        real2.bind(("127.0.0.1", 0))
        real2.listen(8)
        guard_owner = handoff.ListenerOwner(object(), servers=[], listener=boot2)
        guard_owner.adopt_listener(real2)
        real2.close()

        def _fail_ack() -> None:
            raise BrokenPipeError("predecessor closed channel")

        guard_owner.attach_to_loop(
            loop,
            substitute_master=True,
            on_serving=_fail_ack,
        )
        with pytest.raises(BrokenPipeError):
            await loop.create_server(asyncio.Protocol, sock=boot2)
        assert guard_owner.accepting is False
        assert guard_owner.servers == []
        assert guard_owner.socket.fileno() == -1

    asyncio.run(scenario())


@POSIX_ONLY
def test_control_frame_roundtrip_and_peer_pid() -> None:
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        handoff.send_control_frame(parent, b'{"op":"ready","ok":true}')
        assert handoff.recv_control_frame(child) == b'{"op":"ready","ok":true}'
        pid = handoff.peer_pid(child)
        if pid is not None:
            assert pid == os.getpid()
    finally:
        parent.close()
        child.close()


# ---------------------------------------------------------------------------
# 5. Real live multi-process TCP zero-downtime rollover proof (20 Hz hammer)
# ---------------------------------------------------------------------------


def _free_loopback_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _write_generation_wrapper(
    gen_dir: Path,
    *,
    python_exe: str,
    env_dump_path: Path | None = None,
    exit_code: int | None = None,
) -> Path:
    interp = gen_dir / "bin" / "python3"
    interp.parent.mkdir(parents=True, exist_ok=True)
    if exit_code is not None:
        interp.write_text(
            f"#!/bin/sh\necho 'broken successor generation' >&2\nexit {int(exit_code)}\n",
            encoding="utf-8",
        )
    else:
        dump_snippet = ""
        if env_dump_path is not None:
            quoted_dump = shlex.quote(str(env_dump_path))
            dump_snippet = (
                'if [ -n "${LOCAL_OPERATOR_HANDOFF_SOCKET:-}" ]; then\n'
                f'  printf "%s\\n%s\\n" "${{PYTHONPYCACHEPREFIX:-__UNSET__}}" '
                f'"${{PYTHONDONTWRITEBYTECODE:-__UNSET__}}" > {quoted_dump}\n'
                "fi\n"
            )
        interp.write_text(
            f'#!/bin/sh\n{dump_snippet}exec {shlex.quote(python_exe)} "$@"\n',
            encoding="utf-8",
        )
    interp.chmod(0o755)
    return interp


def _reap_pids(pids: set[int]) -> None:
    for pid in sorted(pids):
        if pid <= 1 or pid == os.getpid():
            continue
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                try:
                    os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                except PermissionError:
                    break
                time.sleep(0.05)


def _http_get_json(port: int, path: str, timeout: float = 3.0) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        data = json.loads(body.decode("utf-8")) if body else {}
        return resp.status, data if isinstance(data, dict) else {}
    finally:
        conn.close()


def _wait_health(
    port: int,
    *,
    predicate: Any,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Any = None
    while time.monotonic() < deadline:
        try:
            status, payload = _http_get_json(port, "/health", timeout=2.0)
            raw_result = payload.get("result")
            result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
            if status == 200 and predicate(result):
                return result
            last_err = (status, result)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for /health on port {port}; last={last_err!r}")


def _isolated_serve_env(
    tmp_path: Path, *, install_root: Path, leak_bytecode_env: bool = False
) -> dict[str, str]:
    home = tmp_path / "home"
    cfg = home / ".local-operator"
    home.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "LOCAL_OPERATOR_",
                "LOP_",
                "CMUX_",
                "PYTHONPYCACHEPREFIX",
                "PYTHONDONTWRITEBYTECODE",
            )
        )
    }
    env.update(
        {
            "HOME": str(home),
            "SHELL": "/bin/sh",
            "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "XDG_STATE_HOME": str(home / ".local" / "state"),
            "LOP_INSTALL_ROOT": str(install_root),
        }
    )
    if leak_bytecode_env:
        # Simulate Desktop's leaked bytecode-cache vars on the incumbent so we
        # verify the spawned successor strips BOTH for out-of-bundle targets.
        env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "leaked-pycache")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@POSIX_ONLY
def test_live_zero_downtime_ready_successor_handoff_under_20hz_load(tmp_path: Path) -> None:
    """Real multi-process TCP rollover: zero 503s, zero connection-refused errors.

    Spawns a real ``lop serve`` on an isolated loopback port, hammers BOTH
    ``/health`` and ``/v1/capabilities`` continuously at 20 Hz across a real
    ``SIGUSR1`` rollover (A -> B) AND a second consecutive rollover (B -> C),
    verifying:
    - ZERO HTTP 503 responses
    - ZERO connection-refused / socket errors
    - Successor strips leaked ``PYTHONPYCACHEPREFIX`` / ``PYTHONDONTWRITEBYTECODE``
    - Serve record transitions cleanly to the live successor PID
    - Incumbent exits cleanly with exit code 0
    """
    port = _free_loopback_port()
    gen_b = tmp_path / "gen-b"
    env_dump_b = tmp_path / "successor_b_env.txt"
    _write_generation_wrapper(gen_b, python_exe=sys.executable, env_dump_path=env_dump_b)

    env = _isolated_serve_env(tmp_path, install_root=gen_b, leak_bytecode_env=True)
    cfg = Path(env["LOCAL_OPERATOR_CONFIG_DIR"])
    tracked_pids: set[int] = set()
    proc_a = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "local_operator.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    tracked_pids.add(proc_a.pid)

    stop_hammer = threading.Event()
    records: list[tuple[float, str, int | None, int | None, str | None, str]] = []
    lock = threading.Lock()

    def _hammer() -> None:
        toggle = 0
        while not stop_hammer.is_set():
            path = "/health" if (toggle % 2 == 0) else "/v1/capabilities"
            toggle += 1
            t0 = time.monotonic()
            try:
                status, payload = _http_get_json(port, path, timeout=5.0)
                raw_res = payload.get("result")
                res: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}
                pid_seen = res.get("pid") if isinstance(res.get("pid"), int) else None
                iid_seen = (
                    res.get("instance_id") if isinstance(res.get("instance_id"), str) else None
                )
                with lock:
                    records.append((time.monotonic() - t0, path, status, pid_seen, iid_seen, ""))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    records.append((time.monotonic() - t0, path, None, None, None, repr(exc)))
            stop_hammer.wait(0.05)  # 20 Hz

    hammer_thread = threading.Thread(target=_hammer, name="handoff-20hz-hammer", daemon=True)
    try:
        # Wait for incumbent A to be fully live with rolling_reload_contract published.
        # Incumbent A starts with leaked PYTHONPYCACHEPREFIX + PYTHONDONTWRITEBYTECODE=1
        # (cold-compiling from source), so allow generous boot headroom on loaded hosts.
        health_a = _wait_health(
            port,
            predicate=lambda r: (
                r.get("pid") == proc_a.pid
                and r.get("rolling_reload_contract") == serve_reload.ROLLING_CONTRACT
            ),
            timeout_s=60.0,
        )
        instance_a = str(health_a["instance_id"])
        assert instance_a

        # Confirm /v1/capabilities returns 200 before rollover.
        cap_status, _ = _http_get_json(port, "/v1/capabilities")
        assert cap_status == 200

        hammer_thread.start()
        time.sleep(0.3)

        # Trigger real SIGUSR1 rollover A -> B!
        os.kill(proc_a.pid, cast(int, serve_reload.RELOAD_SIGNAL))

        health_b = _wait_health(
            port,
            predicate=lambda r: (
                isinstance(r.get("pid"), int)
                and r.get("pid") != proc_a.pid
                and r.get("instance_id") != instance_a
                and r.get("rolling_reload_contract") == serve_reload.ROLLING_CONTRACT
            ),
            timeout_s=45.0,
        )
        pid_b = int(health_b["pid"])
        instance_b = str(health_b["instance_id"])
        tracked_pids.add(pid_b)

        # Incumbent A must finish draining and exit cleanly with code 0.
        assert proc_a.wait(timeout=15.0) == 0

        # Confirm leaked bytecode-cache vars were stripped on successor B.
        assert env_dump_b.is_file()
        dumped = env_dump_b.read_text(encoding="utf-8").splitlines()
        assert dumped == ["__UNSET__", "__UNSET__"], f"leaked bytecode env: {dumped}"

        # Serve registry must show ONLY live successor B on the exact bound port.
        live_records = [rec for rec, st in serve_registry.scan(cfg) if st == "live"]
        assert [rec.pid for rec in live_records] == [pid_b]
        assert live_records[0].port == port
        assert live_records[0].instance_id == instance_b
        assert live_records[0].reloadable is True
        # Additive provenance: successor B's record names the predecessor PID
        # whose listener it adopted (the child Desktop/any supervisor spawned).
        assert live_records[0].handoff_from_pid == proc_a.pid

        # Second consecutive rollover (B -> C) proves successor B captured its
        # own ListenerOwner and can hand off indefinitely with zero FD loss.
        os.kill(pid_b, cast(int, serve_reload.RELOAD_SIGNAL))
        health_c = _wait_health(
            port,
            predicate=lambda r: (
                isinstance(r.get("pid"), int)
                and r.get("pid") not in (proc_a.pid, pid_b)
                and r.get("instance_id") not in (instance_a, instance_b)
            ),
            timeout_s=45.0,
        )
        pid_c = int(health_c["pid"])
        tracked_pids.add(pid_c)
        time.sleep(0.5)

        # Successor C's provenance names B (the PID it took the listener from).
        live_records_c = [rec for rec, st in serve_registry.scan(cfg) if st == "live"]
        assert [rec.pid for rec in live_records_c] == [pid_c]
        assert live_records_c[0].handoff_from_pid == pid_b

        stop_hammer.set()
        hammer_thread.join(timeout=5.0)

        with lock:
            snapshot = list(records)

        assert len(snapshot) >= 20, f"expected >=20 probes, got {len(snapshot)}"
        status_503 = [row for row in snapshot if row[2] == 503]
        errors = [row for row in snapshot if row[2] != 200]
        pids_observed = {row[3] for row in snapshot if row[3] is not None}

        assert status_503 == [], f"unexpected 503 responses during rollover: {status_503}"
        assert errors == [], f"unexpected errors/non-200 during rollover: {errors[:5]}"
        assert proc_a.pid in pids_observed
        assert pid_b in pids_observed
        assert pid_c in pids_observed
    finally:
        stop_hammer.set()
        if hammer_thread.is_alive():
            hammer_thread.join(timeout=3.0)
        # Reap any live records under cfg as well in case an extra successor survived.
        try:
            for rec, _ in serve_registry.scan(cfg, reap=False):
                tracked_pids.add(rec.pid)
        except Exception:  # noqa: BLE001
            pass
        _reap_pids(tracked_pids)
        for stream in (proc_a.stdout, proc_a.stderr):
            if stream is not None:
                stream.close()


@POSIX_ONLY
def test_live_failed_successor_leaves_incumbent_serving_with_zero_503s(tmp_path: Path) -> None:
    """Broken target generation crashes before READY -> incumbent keeps serving 100%."""
    port = _free_loopback_port()
    broken_gen = tmp_path / "gen-broken"
    _write_generation_wrapper(broken_gen, python_exe=sys.executable, exit_code=1)

    env = _isolated_serve_env(tmp_path, install_root=broken_gen)
    cfg = Path(env["LOCAL_OPERATOR_CONFIG_DIR"])
    tracked_pids: set[int] = set()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "local_operator.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    tracked_pids.add(proc.pid)

    stop_hammer = threading.Event()
    failures: list[tuple[str, int | None, str]] = []
    ok_count = 0
    lock = threading.Lock()

    def _hammer() -> None:
        nonlocal ok_count
        toggle = 0
        while not stop_hammer.is_set():
            path = "/health" if (toggle % 2 == 0) else "/v1/capabilities"
            toggle += 1
            try:
                status, _ = _http_get_json(port, path, timeout=3.0)
                with lock:
                    if status == 200:
                        ok_count += 1
                    else:
                        failures.append((path, status, ""))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    failures.append((path, None, repr(exc)))
            stop_hammer.wait(0.05)

    hammer_thread = threading.Thread(target=_hammer, name="failed-succ-hammer", daemon=True)
    try:
        health_before = _wait_health(
            port,
            predicate=lambda r: (
                r.get("pid") == proc.pid
                and r.get("rolling_reload_contract") == serve_reload.ROLLING_CONTRACT
            ),
            timeout_s=30.0,
        )
        # Warm /v1/capabilities once so lazy route hydration doesn't eat the 20 Hz budget.
        cap_status, _ = _http_get_json(port, "/v1/capabilities")
        assert cap_status == 200

        hammer_thread.start()
        time.sleep(0.25)

        os.kill(proc.pid, cast(int, serve_reload.RELOAD_SIGNAL))
        # Give incumbent ample time to spawn broken child, detect exit 1, and
        # refuse while collecting at least 20 probes across the failed rollover.
        deadline = time.monotonic() + 15.0
        min_end = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            with lock:
                enough = ok_count >= 20
            if time.monotonic() >= min_end and enough:
                break
            time.sleep(0.05)

        health_after = _wait_health(
            port,
            predicate=lambda r: r.get("pid") == proc.pid,
            timeout_s=5.0,
        )
        assert health_after["instance_id"] == health_before["instance_id"]
        assert proc.poll() is None

        stop_hammer.set()
        hammer_thread.join(timeout=5.0)
        assert ok_count >= 20
        assert failures == [], f"incumbent emitted errors/503s on failed successor: {failures}"
    finally:
        stop_hammer.set()
        if hammer_thread.is_alive():
            hammer_thread.join(timeout=3.0)
        try:
            for rec, _ in serve_registry.scan(cfg, reap=False):
                tracked_pids.add(rec.pid)
        except Exception:  # noqa: BLE001
            pass
        _reap_pids(tracked_pids)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


@POSIX_ONLY
def test_ready_successor_nack_after_pause_resumes_incumbent_with_zero_503s(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If successor NACKs after COMMIT, incumbent resumes accepting & stays open."""
    nack_script = tmp_path / "gen-nack" / "bin" / "python3"
    nack_script.parent.mkdir(parents=True, exist_ok=True)
    helper = tmp_path / "nack_peer.py"
    helper.write_text(
        """
import json, os, socket
from local_operator import service_handoff as sh
sock_path = os.environ["LOCAL_OPERATOR_HANDOFF_SOCKET"]
token = os.environ["LOCAL_OPERATOR_HANDOFF_TOKEN"]
c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
c.connect(sock_path)
ready = {"op": "ready", "token": token, "pid": os.getpid(), "instance_id": "nack-1"}
sh.send_control_frame(c, json.dumps(ready).encode())
decision = json.loads(sh.recv_control_frame(c).decode())
if decision.get("op") == "commit_fd":
    transferred, _payload = sh.receive_listener(c)
    transferred.close()
    nack = {"op": "nack", "token": token, "reason": "simulated bind failure"}
    sh.send_control_frame(c, json.dumps(nack).encode())
c.close()
""".strip() + "\n",
        encoding="utf-8",
    )
    nack_script.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(helper))}\n",
        encoding="utf-8",
    )
    nack_script.chmod(0o755)

    class _Fence:
        def __init__(self) -> None:
            self.begun = 0
            self.ended = 0

        def begin_reload(self) -> None:
            self.begun += 1

        def end_reload(self) -> None:
            self.ended += 1

        def reload_blocker(self) -> str | None:
            return None

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        master.bind(("127.0.0.1", 0))
        master.listen(8)
        port = master.getsockname()[1]
        owner = handoff.ListenerOwner(object(), servers=[], listener=master)
        owner.attach_to_loop(loop)
        srv = await loop.create_server(asyncio.Protocol, sock=master)
        hub = _Fence()
        sched = _Fence()
        app = SimpleNamespace(
            state=SimpleNamespace(
                **{
                    serve_reload.LISTENER_FD_ATTR: owner.socket.fileno(),
                    serve_registry.ANNOUNCED_STATE_ATTR: ("127.0.0.1", port),
                    serve_reload.FENCE_ATTR: True,
                    serve_reload.REQUESTS_ATTR: 0,
                    serve_reload.ADMISSION_ATTR: False,
                    "hub_sync": hub,
                    "scheduler_service": sched,
                    "desktop_sessions": None,
                    "listener_owner": owner,
                }
            )
        )
        monkeypatch.setattr("local_operator.update.current_interpreter", lambda: nack_script)
        monkeypatch.setattr(
            "local_operator.update.current_install_root", lambda: tmp_path / "gen-nack"
        )
        monkeypatch.setattr(
            "local_operator.update.process_install_root", lambda: str(tmp_path / "gen-old")
        )
        monkeypatch.delenv(desktop.TOKEN_ENV, raising=False)
        monkeypatch.setattr(desktop, "_SPAWN_BEARER", None)
        monkeypatch.delenv(serve_reload.HANDOFF_MODE_ENV, raising=False)
        monkeypatch.delenv(serve_reload.ALLOW_PID_CHANGE_ENV, raising=False)

        watch = serve_reload.ReloadWatch(cast(Any, app))
        try:
            with pytest.raises(serve_reload.ReloadRefusal, match="simulated bind failure"):
                await watch.perform()
            assert owner.accepting is True, "incumbent must resume accepting after NACK"
            assert getattr(app.state, serve_reload.ADMISSION_ATTR) is False
            assert hub.begun == 1 and hub.ended == 1
            assert sched.begun == 1 and sched.ended == 1
            # Prove the resumed incumbent still accepts TCP connections on the same port.
            probe = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            probe.close()
        finally:
            owner.pause_accept()
            for s in owner.servers:
                await s.wait_closed()
            srv.close()
            await srv.wait_closed()
            owner.close_master()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 6. Wave 1 remediation regressions (BLOCKER-1..3, MAJOR-1..3, MINOR-1..2)
# ---------------------------------------------------------------------------


def test_services_await_relocations_and_update_serve_moves_detect_pid_changing_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCKER-1: Ready-successor PID change on the same (host, port) settles cleanly."""
    old_rec = SimpleNamespace(
        pid=1001,
        host="127.0.0.1",
        port=1111,
        instance_id="iid-old",
        version="0.136.22",
        source_ref="",
        install_root="/gen/old",
    )
    new_rec = SimpleNamespace(
        pid=2002,
        host="127.0.0.1",
        port=1111,
        instance_id="iid-new",
        version="0.136.23",
        source_ref="",
        install_root="/gen/new",
    )
    unrelated_rec = SimpleNamespace(
        pid=3003,
        host="127.0.0.1",
        port=1112,
        instance_id="iid-other",
        version="0.136.23",
        source_ref="",
        install_root="/gen/new",
    )

    # First poll sees both incumbent and successor transiently; second poll sees
    # incumbent unpublished and successor live -> settles immediately without retry.
    polls = iter([[old_rec, new_rec], [new_rec]])
    now = [0.0]

    def _monotonic() -> float:
        return now[0]

    def _sleep(dt: float) -> None:
        now[0] += dt

    monkeypatch.setattr(lop_services, "_current_stamp", lambda: None)
    retries: list[Any] = []
    out = lop_services._await_relocations(
        [old_rec],
        scan=lambda: next(polls, [new_rec]),
        wait_s=10.0,
        monotonic=_monotonic,
        sleep=_sleep,
        retry=lambda *a, **kw: retries.append((a, kw)) or True,
    )
    assert len(out) == 1
    assert out[0].warnings == ()
    assert "0.136.23" in out[0].lines[0]
    assert "(pid 2002)" in out[0].lines[0]
    assert retries == []

    # An unrelated daemon on a DIFFERENT port must NOT satisfy old_rec's relocation.
    now[0] = 0.0
    retries_miss: list[Any] = []
    out_miss = lop_services._await_relocations(
        [old_rec],
        scan=lambda: [unrelated_rec],
        wait_s=0.3,
        monotonic=_monotonic,
        sleep=_sleep,
        retry=lambda *a, **kw: retries_miss.append((a, kw)) or True,
    )
    assert len(out_miss) == 1
    assert len(retries_miss) == 1
    assert out_miss[0].warnings
    assert "retrying" in out_miss[0].warnings[0].lower()

    # update._serve_moves reports moved=True for PID-changing handoff on same (host, port)
    # and moved=False for an unrelated daemon on another port.
    moves = lop_update._serve_moves(
        before={1001: old_rec},
        after={2002: new_rec, 3003: unrelated_rec},
    )
    by_pid = {m.pid: m for m in moves}
    assert by_pid[2002] == lop_update.ServeMove(
        pid=2002, before="0.136.22", after="0.136.23", moved=True, instance="iid-new"
    )
    assert by_pid[3003] == lop_update.ServeMove(
        pid=3003, before="", after="0.136.23", moved=False, instance="iid-other"
    )

    # Phase 13A + 13B composition: when a new-PID successor is already live on
    # (host, port) right at resignal_after_s while the incumbent is unpublishing,
    # _await_relocations MUST NOT send a spurious retry SIGUSR1 to the incumbent.
    now[0] = 0.0
    resignals_overlap: list[int] = []
    overlap_polls = iter([[old_rec, new_rec], [new_rec]])
    out_overlap = lop_services._await_relocations(
        [old_rec],
        scan=lambda: next(overlap_polls, [new_rec]),
        wait_s=5.0,
        monotonic=_monotonic,
        sleep=_sleep,
        resignal=lambda rec: resignals_overlap.append(rec.pid) or True,
        resignal_after_s=0.0,
    )
    assert len(out_overlap) == 1
    assert out_overlap[0].warnings == ()
    assert "(pid 2002)" in out_overlap[0].lines[0]
    assert resignals_overlap == []

    # Conversely, when the incumbent genuinely stayed on the old build past
    # resignal_after_s with NO successor yet, resignal fires once and a
    # subsequent PID-changing rollover settles immediately.
    now[0] = 0.0
    resignals_retry: list[int] = []

    def _scan_after_resignal() -> list[Any]:
        return [new_rec] if resignals_retry else [old_rec]

    out_retry = lop_services._await_relocations(
        [old_rec],
        scan=_scan_after_resignal,
        wait_s=5.0,
        monotonic=_monotonic,
        sleep=_sleep,
        resignal=lambda rec: resignals_retry.append(rec.pid) or True,
        resignal_after_s=0.1,
    )
    assert resignals_retry == [1001]
    assert len(out_retry) == 1
    assert out_retry[0].warnings == ()
    assert "(pid 2002)" in out_retry[0].lines[0]


@POSIX_ONLY
def test_ack_timeout_rollback_closes_conn_and_reaps_successor_before_resuming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """BLOCKER-2a: On ACK timeout, conn is closed and proc is reaped BEFORE resume_accept."""
    stalled_script = tmp_path / "gen-stall" / "bin" / "python3"
    stalled_script.parent.mkdir(parents=True, exist_ok=True)
    helper = tmp_path / "stalled_peer.py"
    helper.write_text(
        """
import json, os, socket, time
from local_operator import service_handoff as sh
sock_path = os.environ["LOCAL_OPERATOR_HANDOFF_SOCKET"]
token = os.environ["LOCAL_OPERATOR_HANDOFF_TOKEN"]
c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
c.connect(sock_path)
ready = {"op": "ready", "token": token, "pid": os.getpid(), "instance_id": "stall-1"}
sh.send_control_frame(c, json.dumps(ready).encode())
decision = json.loads(sh.recv_control_frame(c).decode())
if decision.get("op") == "commit_fd":
    transferred, _payload = sh.receive_listener(c)
    time.sleep(30.0)
""".strip() + "\n",
        encoding="utf-8",
    )
    stalled_script.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(helper))}\n",
        encoding="utf-8",
    )
    stalled_script.chmod(0o755)

    events: list[str] = []
    real_reap = serve_reload._reap_successor

    def _spy_reap(proc: subprocess.Popen[Any]) -> None:
        events.append("reap_start")
        real_reap(proc)
        assert proc.poll() is not None, "successor must be dead after reap"
        events.append("reap_done")

    class _OrderFence:
        def __init__(self, label: str) -> None:
            self.label = label

        def begin_reload(self) -> None:
            events.append(f"{self.label}.begin")

        def end_reload(self) -> None:
            events.append(f"{self.label}.end")

        def reload_blocker(self) -> str | None:
            return None

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        master.bind(("127.0.0.1", 0))
        master.listen(8)
        port = master.getsockname()[1]
        owner = handoff.ListenerOwner(object(), servers=[], listener=master)
        owner.attach_to_loop(loop)
        srv = await loop.create_server(asyncio.Protocol, sock=master)

        orig_resume = owner.resume_accept

        async def _spy_resume() -> None:
            events.append("resume_accept")
            await orig_resume()

        monkeypatch.setattr(owner, "resume_accept", _spy_resume)
        monkeypatch.setattr(serve_reload, "_reap_successor", _spy_reap)
        monkeypatch.setattr(serve_reload, "HANDOFF_ACK_TIMEOUT_S", 0.2)
        monkeypatch.setattr("local_operator.update.current_interpreter", lambda: stalled_script)
        monkeypatch.setattr(
            "local_operator.update.current_install_root", lambda: tmp_path / "gen-stall"
        )
        monkeypatch.setattr(
            "local_operator.update.process_install_root", lambda: str(tmp_path / "gen-old")
        )
        monkeypatch.delenv(desktop.TOKEN_ENV, raising=False)
        monkeypatch.setattr(desktop, "_SPAWN_BEARER", None)
        monkeypatch.delenv(serve_reload.HANDOFF_MODE_ENV, raising=False)
        monkeypatch.delenv(serve_reload.ALLOW_PID_CHANGE_ENV, raising=False)

        app = SimpleNamespace(
            state=SimpleNamespace(
                **{
                    serve_reload.LISTENER_FD_ATTR: owner.socket.fileno(),
                    serve_registry.ANNOUNCED_STATE_ATTR: ("127.0.0.1", port),
                    serve_reload.FENCE_ATTR: True,
                    serve_reload.REQUESTS_ATTR: 0,
                    serve_reload.ADMISSION_ATTR: False,
                    "hub_sync": _OrderFence("hub"),
                    "scheduler_service": _OrderFence("scheduler"),
                    "desktop_sessions": None,
                    "listener_owner": owner,
                }
            )
        )
        watch = serve_reload.ReloadWatch(cast(Any, app))
        try:
            with pytest.raises(serve_reload.ReloadRefusal, match="did not ACK"):
                await watch.perform()
            assert "reap_done" in events
            assert "resume_accept" in events
            assert events.index("reap_done") < events.index("resume_accept")
            assert events.index("reap_done") < events.index("hub.end")
            assert events.index("reap_done") < events.index("scheduler.end")
            probe = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            probe.close()
        finally:
            owner.pause_accept()
            for s in owner.servers:
                await s.wait_closed()
            srv.close()
            await srv.wait_closed()
            owner.close_master()

    asyncio.run(scenario())


@POSIX_ONLY
def test_accept_ready_connection_never_drops_connections_across_rapid_poll_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAJOR-1: Persistent accept task drops 0/40 rapid connections under 2ms poll ticks."""
    monkeypatch.setattr(serve_reload, "HANDOFF_WAIT_POLL_S", 0.002)

    class _AliveProc:
        pid = os.getpid()

        def poll(self) -> None:
            return None

    async def scenario() -> None:
        control_dir, control_sock, sock_path = serve_reload._create_handoff_control_socket()
        try:
            for idx in range(40):
                tok = f"tok-{idx}"
                delay = (idx % 6) * 0.001

                def _dial(token_val: str = tok, wait_s: float = delay) -> None:
                    time.sleep(wait_s)
                    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        c.connect(str(sock_path))
                        frame = json.dumps(
                            {
                                "op": "ready",
                                "token": token_val,
                                "pid": os.getpid(),
                                "instance_id": f"i-{token_val}",
                            }
                        ).encode("utf-8")
                        handoff.send_control_frame(c, frame)
                        # Keep peer open briefly until server reads the frame.
                        time.sleep(0.01)
                    finally:
                        c.close()

                t = threading.Thread(target=_dial, daemon=True)
                t.start()
                conn, msg = await serve_reload._accept_ready_connection(
                    control_sock,
                    cast(Any, _AliveProc()),
                    token=tok,
                    timeout_s=2.0,
                )
                conn.close()
                t.join(timeout=2.0)
                assert msg["token"] == tok
        finally:
            control_sock.close()
            serve_reload._remove_handoff_control_dir(control_dir)

    asyncio.run(scenario())


@POSIX_ONLY
def test_successor_rejects_mismatched_predecessor_pid_before_sending_token() -> None:
    """MINOR-1: Successor checks peer_pid == predecessor_pid BEFORE revealing token."""
    raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
    sock_path = Path(raw_dir) / "c.sock"
    if len(os.fsencode(str(sock_path))) > 96:
        serve_reload._remove_handoff_control_dir(Path(raw_dir))
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108
        sock_path = Path(raw_dir) / "c.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    received = bytearray()

    def _accept_and_read() -> None:
        conn, _ = srv.accept()
        try:
            conn.settimeout(1.0)
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                received.extend(chunk)
        except OSError:
            pass
        finally:
            conn.close()

    try:
        srv.bind(str(sock_path))
        srv.listen(2)
        reader = threading.Thread(target=_accept_and_read, daemon=True)
        reader.start()
        env = serve_reload.SuccessorHandoffEnv(
            socket_path=sock_path,
            token="canary-secret-token-must-never-be-sent",
            host="127.0.0.1",
            port=1111,
            listener_ino="0:0",
            predecessor_pid=os.getpid() + 99999,
        )
        with pytest.raises(serve_reload.HandoffAborted, match="peer pid mismatch"):
            serve_reload._exchange_successor_ready_and_commit(env, "succ-iid")
        reader.join(timeout=2.0)
        assert b"canary-secret-token" not in bytes(received)
        assert bytes(received) == b""
    finally:
        srv.close()
        serve_reload._remove_handoff_control_dir(Path(raw_dir))


@POSIX_ONLY
def test_ready_successor_carries_hot_session_ids_across_commit() -> None:
    """MINOR-2: Incumbent hot session IDs travel in COMMIT and populate HandoffCommitHandle."""

    class _Pool:
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return ("sess-alpha", "sess-beta", "sess-alpha")

    incumbent_app = SimpleNamespace(state=SimpleNamespace(desktop_sessions=_Pool()))
    captured = serve_reload._capture_hot_session_ids(incumbent_app)
    assert captured == ("sess-alpha", "sess-beta")

    async def scenario() -> None:
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
        sock_path = Path(raw_dir) / "c.sock"
        if len(os.fsencode(str(sock_path))) > 96:
            serve_reload._remove_handoff_control_dir(Path(raw_dir))
            raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108
            sock_path = Path(raw_dir) / "c.sock"
        ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            ctrl.bind(str(sock_path))
            ctrl.listen(2)
            master.bind(("127.0.0.1", 0))
            master.listen(4)
            port = int(master.getsockname()[1])
            bootstrap.bind(("127.0.0.1", 0))
            bootstrap.listen(4)
            inc_owner = handoff.ListenerOwner(object(), servers=[], listener=master)
            succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)
            token = "commit-hot-token"

            def _predecessor() -> None:
                conn, _ = ctrl.accept()
                try:
                    raw = handoff.recv_control_frame(conn)
                    assert json.loads(raw.decode())["op"] == "ready"
                    handoff.send_control_frame(
                        conn, json.dumps({"op": "commit_fd", "token": token}).encode()
                    )
                    commit_frame = json.dumps(
                        {
                            "op": "commit",
                            "token": token,
                            "listener_ino": inc_owner.listener_ino,
                            "host": "127.0.0.1",
                            "port": port,
                            "from_pid": os.getpid(),
                            "hot_session_ids": list(captured),
                        }
                    ).encode()
                    inc_owner.pass_control(conn, commit_frame)
                    ack = json.loads(handoff.recv_control_frame(conn).decode())
                    assert ack["op"] == "ack"
                finally:
                    conn.close()

            pred = threading.Thread(target=_predecessor, daemon=True)
            pred.start()
            succ_app = SimpleNamespace(
                state=SimpleNamespace(listener_owner=succ_owner, instance_id="succ-hot")
            )
            env = serve_reload.SuccessorHandoffEnv(
                socket_path=sock_path,
                token=token,
                host="127.0.0.1",
                port=port,
                listener_ino=inc_owner.listener_ino,
                predecessor_pid=os.getpid(),
            )
            handle = await serve_reload.await_successor_handoff_commit(succ_app, env)
            assert handle.hot_session_ids == ("sess-alpha", "sess-beta")
            assert handle.predecessor_pid == os.getpid()
            handle.send_ack()
            pred.join(timeout=3.0)
            inc_owner.close_master()
            succ_owner.close_master()
        finally:
            ctrl.close()
            master.close()
            bootstrap.close()
            serve_reload._remove_handoff_control_dir(Path(raw_dir))

    asyncio.run(scenario())


@POSIX_ONLY
def test_ready_successor_defers_record_and_schedules_until_after_ack_and_cleans_up_on_ack_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """BLOCKER-2b & MAJOR-2: Zero record/schedule load before ACK; clean rollback on ACK failure."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))

    orig_resolved = serve_app_mod.desktop_sessions.resolved_off_loop

    async def _run_lifespan_case(*, fail_ack: bool) -> None:
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
        sock_path = Path(raw_dir) / "c.sock"
        if len(os.fsencode(str(sock_path))) > 96:
            serve_reload._remove_handoff_control_dir(Path(raw_dir))
            raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108
            sock_path = Path(raw_dir) / "c.sock"
        ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        created_schedule_id: list[str] = []
        ready_seen = threading.Event()
        release_commit = threading.Event()
        ack_received: list[dict[str, Any]] = []
        predecessor_error: list[BaseException] = []
        try:
            ctrl.bind(str(sock_path))
            ctrl.listen(2)
            master.bind(("127.0.0.1", 0))
            master.listen(4)
            port = int(master.getsockname()[1])
            bootstrap.bind(("127.0.0.1", 0))
            bootstrap.listen(4)
            inc_owner = handoff.ListenerOwner(object(), servers=[], listener=master)
            succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)
            token = f"lifespan-tok-{fail_ack}"

            def _predecessor() -> None:
                try:
                    conn, _ = ctrl.accept()
                    try:
                        raw = handoff.recv_control_frame(conn)
                        assert json.loads(raw.decode())["op"] == "ready"
                        ready_seen.set()
                        assert release_commit.wait(timeout=10.0)
                        handoff.send_control_frame(
                            conn, json.dumps({"op": "commit_fd", "token": token}).encode()
                        )
                        commit_frame = json.dumps(
                            {
                                "op": "commit",
                                "token": token,
                                "listener_ino": inc_owner.listener_ino,
                                "host": "127.0.0.1",
                                "port": port,
                                "from_pid": os.getpid(),
                                "hot_session_ids": ["11111111-1111-1111-1111-111111111111"],
                            }
                        ).encode()
                        inc_owner.pass_control(conn, commit_frame)
                        if fail_ack:
                            # Simulate incumbent ACK-timeout rollback closing conn BEFORE ACK.
                            conn.close()
                            return
                        ack_raw = handoff.recv_control_frame(conn)
                        ack_received.append(json.loads(ack_raw.decode()))
                    finally:
                        try:
                            conn.close()
                        except OSError:
                            pass
                except BaseException as exc:  # noqa: BLE001
                    predecessor_error.append(exc)

            pred = threading.Thread(target=_predecessor, daemon=True)
            pred.start()

            monkeypatch.setenv(serve_reload.HANDOFF_SOCKET_ENV, str(sock_path))
            monkeypatch.setenv(serve_reload.HANDOFF_TOKEN_ENV, token)
            monkeypatch.setenv(serve_reload.HANDOFF_HOST_ENV, "127.0.0.1")
            monkeypatch.setenv(serve_reload.HANDOFF_PORT_ENV, str(port))
            monkeypatch.setenv(serve_reload.HANDOFF_INO_ENV, inc_owner.listener_ino)
            monkeypatch.setenv(serve_reload.HANDOFF_PREDECESSOR_PID_ENV, str(os.getpid()))

            test_app = FastAPI(lifespan=serve_app_mod.lifespan)
            test_app.state.listener_owner = succ_owner
            seeded_hot_ids: list[tuple[str, ...]] = []

            async def _spy_desktop_sessions(app_arg: Any) -> Any:
                mod = await orig_resolved(app_arg)
                orig_pool_for = mod.pool_for

                class _PoolProxy:
                    def __init__(self, inner: Any) -> None:
                        self._inner = inner

                    def seed_prewarm_handoff(self, ids: Any) -> int:
                        seeded_hot_ids.append(tuple(ids))
                        return 0

                    def __getattr__(self, name: str) -> Any:
                        return getattr(self._inner, name)

                def _patched_pool_for(a: Any) -> Any:
                    return _PoolProxy(orig_pool_for(a))

                return SimpleNamespace(
                    pool_for=_patched_pool_for,
                    arm_boot_handoff_prewarm=mod.arm_boot_handoff_prewarm,
                    arm_boot_listed_facade_prewarm=lambda *_a, **_kw: asyncio.sleep(0, result=0),
                )

            monkeypatch.setattr(
                serve_app_mod,
                "desktop_sessions",
                SimpleNamespace(resolved_off_loop=_spy_desktop_sessions),
            )

            cm = test_app.router.lifespan_context(test_app)
            enter_task = asyncio.create_task(cm.__aenter__())
            try:
                # Wait for successor to reach READY (while incumbent is still open).
                deadline = time.monotonic() + 15.0
                while not ready_seen.is_set():
                    if enter_task.done():
                        await enter_task
                    assert time.monotonic() < deadline, "successor never reached READY"
                    await asyncio.sleep(0.02)

                # While parked at READY (before COMMIT/ACK):
                # 1. No serve record exists yet.
                assert serve_registry.scan(config_dir, reap=False) == []
                # 2. Scheduler loaded ZERO schedules (MAJOR-2).
                assert test_app.state.scheduler_service.scheduler.get_jobs() == []
                assert not test_app.state.scheduler_service._reload_admission.is_set()

                # Simulate a brand-new agent + recurring schedule created on the
                # open incumbent WHILE successor is parked at READY.
                if not fail_ack:
                    reg = AgentRegistry(config_dir=config_dir, refresh_interval=0.0)
                    agent = reg.create_agent(
                        AgentEditFields.model_validate(
                            {"name": "mid-boot-agent", "description": "created during boot"}
                        )
                    )
                    sched_id = uuid4()
                    sched = Schedule(
                        id=sched_id,
                        agent_id=UUID(agent.id),
                        prompt="post-cutover recurring job",
                        interval=15,
                        unit=ScheduleUnit.MINUTES,
                        start_time_utc=datetime(2099, 1, 1, tzinfo=timezone.utc),
                        is_active=True,
                    )
                    state = reg.load_agent_state(agent.id)
                    state.schedules.append(sched)
                    reg.save_agent_state(agent.id, state)
                    created_schedule_id.append(str(sched_id))

                release_commit.set()
                await enter_task

                # Even right after COMMIT / lifespan __aenter__ (BEFORE create_server + ACK):
                # ZERO serve record on disk and scheduler STILL fenced with ZERO jobs!
                assert serve_registry.scan(config_dir, reap=False) == []
                assert test_app.state.scheduler_service.scheduler.get_jobs() == []
                assert not test_app.state.scheduler_service._reload_admission.is_set()

                loop = asyncio.get_running_loop()
                if fail_ack:
                    # Wait briefly for predecessor thread to close its end of conn
                    # so send_ack() hits BrokenPipeError / ECONNRESET deterministically.
                    pred.join(timeout=3.0)
                    with pytest.raises((OSError, handoff.HandoffError)):
                        await loop.create_server(asyncio.Protocol, sock=bootstrap)
                    # Let AsyncIOScheduler's call_soon_threadsafe shutdown tick run.
                    await asyncio.sleep(0)
                    # Do NOT call cm.__aexit__() — simulating uvicorn skipping
                    # lifespan.shutdown() on startup failure!
                    assert serve_registry.scan(config_dir, reap=False) == []
                    assert succ_owner.accepting is False
                    assert succ_owner.servers == []
                    assert succ_owner.socket.fileno() == -1
                    assert not test_app.state.scheduler_service.scheduler.running
                    return

                srv = await loop.create_server(asyncio.Protocol, sock=bootstrap)
                try:
                    pred.join(timeout=3.0)
                    assert predecessor_error == []
                    assert len(ack_received) == 1 and ack_received[0]["op"] == "ack"
                    # Serve record is published immediately after ACK succeeds.
                    live = [
                        r for r, st in serve_registry.scan(config_dir, reap=False) if st == "live"
                    ]
                    assert [r.pid for r in live] == [os.getpid()]
                    assert live[0].port == port
                    assert live[0].handoff_from_pid == os.getpid()

                    # Post-ACK activation refreshes AgentRegistry, loads the schedule
                    # created during warm-boot, unfences scheduler, and seeds hot IDs.
                    act_deadline = time.monotonic() + 5.0
                    while time.monotonic() < act_deadline:
                        sched = test_app.state.scheduler_service.scheduler
                        job_ids = {j.id for j in sched.get_jobs()}
                        if created_schedule_id[0] in job_ids and seeded_hot_ids:
                            break
                        await asyncio.sleep(0.02)
                    sched = test_app.state.scheduler_service.scheduler
                    job_ids = {j.id for j in sched.get_jobs()}
                    assert created_schedule_id[0] in job_ids
                    assert test_app.state.scheduler_service._reload_admission.is_set()
                    assert seeded_hot_ids == [("11111111-1111-1111-1111-111111111111",)]
                finally:
                    srv.close()
                    await srv.wait_closed()
                    await cm.__aexit__(None, None, None)
            finally:
                if not enter_task.done():
                    enter_task.cancel()
                    await asyncio.gather(enter_task, return_exceptions=True)
                inc_owner.close_master()
                succ_owner.close_master()
        finally:
            ctrl.close()
            master.close()
            bootstrap.close()
            serve_reload._remove_handoff_control_dir(Path(raw_dir))

    asyncio.run(_run_lifespan_case(fail_ack=True))
    asyncio.run(_run_lifespan_case(fail_ack=False))


# ---------------------------------------------------------------------------
# 6. Phase 20: Session env sanitization + off-loop spawn_disclaimed handoff
# ---------------------------------------------------------------------------


def test_successor_env_strips_leaked_session_and_runtime_vars(tmp_path: Path) -> None:
    """``successor_env`` strips per-session/runtime/wake leaks while keeping serve config."""
    gen_interp = (
        tmp_path
        / "generations"
        / "20270101T000000Z-0.136.43"
        / "tools"
        / "local-operator"
        / "bin"
        / "python3"
    )
    gen_interp.parent.mkdir(parents=True, exist_ok=True)
    gen_interp.write_text("#!/bin/sh\n", encoding="utf-8")

    leaked = {
        "LOCAL_OPERATOR_SESSION_ID": "sess-leaked-1",
        "LOCAL_OPERATOR_SCRATCHPAD": "/tmp/leaked-scratch",
        "LOCAL_OPERATOR_GUARD_HOST_CAN_ANSWER": "1",
        "LOCAL_OPERATOR_RESOLVED_MEMORY_MB": "2048",
        "LOCAL_OPERATOR_HEAVY_LEASE": "slot:4",
        "LOP_MOBILE_CHILD_CWD": "/tmp/leaked-cwd",
        "LOP_MOBILE_CHILD_RESUME": "sess-leaked-resume",
        "LOP_MOBILE_CHILD_PROVIDER": "openai",
        "LOP_MOBILE_CHILD_MODEL": "gpt-5",
        "LOP_MOBILE_CHILD_EFFORT": "high",
        "LOP_MOBILE_CHILD_FAST": "1",
        "LOP_RUNTIME_ADOPT_SESSION": "1",
        "LOP_RUNTIME_DEFER_MATERIALISE": "1",
        "LOP_RUNTIME_GOAL_WAKE_DUE": "1700000000",
        "LOP_SPAWN_CHAIN": '[{"pid":123,"argv0":"lop"}]',
    }
    legitimate = {
        "PATH": "/usr/bin:/bin",
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "cfg"),
        "LOCAL_OPERATOR_DEBUG": "1",
        "LOCAL_OPERATOR_PATH_PRIMED": "1",
        "LOCAL_OPERATOR_RELOAD_ALLOW_PID_CHANGE": "1",
    }
    cleaned = serve_reload.successor_env(
        gen_interp,
        base={**legitimate, **leaked},
        extra={"LOCAL_OPERATOR_SESSION_ID": "explicit-override", "CUSTOM_EXTRA": "yes"},
    )
    for key in leaked:
        if key == "LOCAL_OPERATOR_SESSION_ID":
            assert cleaned[key] == "explicit-override"
        else:
            assert key not in cleaned, f"leaked session env var survived: {key}"
    for key, val in legitimate.items():
        assert cleaned[key] == val
    assert cleaned["CUSTOM_EXTRA"] == "yes"

    # Without extra overrides, ALL leaked vars are absent.
    cleaned_no_extra = serve_reload.successor_env(gen_interp, base={**legitimate, **leaked})
    for key in leaked:
        assert key not in cleaned_no_extra, f"leaked session env var survived: {key}"


@POSIX_ONLY
@pytest.mark.parametrize("double_cancel", [False, True])
def test_ready_successor_spawns_off_main_thread_and_protects_bearer_fd_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, double_cancel: bool
) -> None:
    """``_perform_ready_successor`` spawns via ``spawn_disclaimed`` off MainThread.

    On single OR double mid-spawn cancellation, ``bearer_fd`` stays open until
    ``spawn_disclaimed`` finishes, is closed afterwards, ``record_spawn_chain``
    is disabled, and any spawned successor is reaped cleanly.
    """
    from local_operator import macos_disclaim

    entered = threading.Event()
    release = threading.Event()
    reaped_event = threading.Event()
    observed: dict[str, Any] = {}
    reaped: list[Any] = []

    class _FakeSuccessor:
        pid = 987654
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

    fake_proc = _FakeSuccessor()

    def _fake_spawn(argv: list[str], **kwargs: Any) -> Any:
        observed["off_main_thread"] = threading.current_thread() is not threading.main_thread()
        observed["pass_fds"] = tuple(kwargs.get("pass_fds", ()))
        observed["env"] = dict(kwargs.get("env") or {})
        observed["record_spawn_chain"] = kwargs.get("record_spawn_chain")
        entered.set()
        release.wait(timeout=10.0)
        # Verify bearer_fd is STILL open inside spawn_disclaimed even after
        # single or double cancellation of the reload coroutine mid-spawn.
        fds = observed["pass_fds"]
        assert len(fds) == 1
        os.fstat(fds[0])
        observed["fd_open_during_spawn"] = True
        return fake_proc

    def _fake_reap(proc: Any) -> None:
        proc.returncode = -15
        reaped.append(proc)
        reaped_event.set()

    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    monkeypatch.setattr(
        desktop,
        "spawn_bearer_handoff",
        lambda: ({"LOCAL_OPERATOR_DESKTOP_TOKEN_FD": str(r_fd)}, r_fd),
    )
    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", _fake_spawn)
    monkeypatch.setattr(serve_reload, "_reap_successor", _fake_reap)
    monkeypatch.setenv("LOCAL_OPERATOR_SESSION_ID", "leaked-parent-session")
    monkeypatch.setenv("LOP_MOBILE_CHILD_RESUME", "leaked-child-resume")

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        master.bind(("127.0.0.1", 0))
        master.listen(4)
        port = master.getsockname()[1]
        owner = handoff.ListenerOwner(object(), servers=[], listener=master)
        owner.attach_to_loop(loop)
        srv = await loop.create_server(asyncio.Protocol, sock=master)
        plan = serve_reload.ReloadPlan(
            interpreter=Path(sys.executable),
            target_root=tmp_path / "gen-new",
            loaded_root=tmp_path / "gen-old",
            listener_fd=owner.socket.fileno(),
            host="127.0.0.1",
            port=port,
        )
        hub = SimpleNamespace(
            begin_reload=lambda: None,
            end_reload=lambda: None,
            reload_blocker=lambda: None,
        )
        app = SimpleNamespace(
            state=SimpleNamespace(
                **{
                    serve_reload.LISTENER_FD_ATTR: owner.socket.fileno(),
                    serve_registry.ANNOUNCED_STATE_ATTR: ("127.0.0.1", port),
                    serve_reload.FENCE_ATTR: True,
                    serve_reload.REQUESTS_ATTR: 0,
                    serve_reload.ADMISSION_ATTR: False,
                    "hub_sync": hub,
                    "scheduler_service": None,
                    "desktop_sessions": None,
                    "listener_owner": owner,
                }
            )
        )
        watch = serve_reload.ReloadWatch(cast(Any, app))
        task = asyncio.create_task(watch._perform_ready_successor(plan, owner))
        try:
            assert await asyncio.to_thread(entered.wait, 5.0)
            task.cancel()
            await asyncio.sleep(0.02)
            if double_cancel:
                # Second cancellation aborts awaiting spawn_task BEFORE worker finishes;
                # bearer_fd must STILL stay open until the worker exits.
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5.0)
                os.fstat(r_fd)
                release.set()
                assert await asyncio.to_thread(reaped_event.wait, 5.0)
            else:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5.0)
        finally:
            release.set()
            srv.close()
            await srv.wait_closed()
            owner.close_master()
            master.close()

    asyncio.run(scenario())
    assert observed["off_main_thread"] is True
    assert observed["fd_open_during_spawn"] is True
    assert observed["record_spawn_chain"] is False
    assert "LOCAL_OPERATOR_SESSION_ID" not in observed["env"]
    assert "LOP_MOBILE_CHILD_RESUME" not in observed["env"]
    assert reaped == [fake_proc]
    # bearer_fd must be closed once the worker exits.
    with pytest.raises(OSError):
        os.fstat(r_fd)


# ---------------------------------------------------------------------------
# 7. Phase 23: Claimed desktop plane handoff, pre-READY warm gate & ordering
# ---------------------------------------------------------------------------


def _http_request_json(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, data if isinstance(data, dict) else {}
    finally:
        conn.close()


@POSIX_ONLY
def test_ready_successor_claimed_desktop_handoff_commit_negative_and_compat_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """COMMIT ``claimed_desktop`` restores the plane fail-closed, never logs key, keeps compat."""
    import logging

    import httpx

    from local_operator.config import ConfigManager
    from local_operator.server.routes import desktop_claim
    from local_operator.server.routes import settings as settings_routes

    monkeypatch.delenv(desktop.TOKEN_ENV, raising=False)
    monkeypatch.delenv(desktop.ORIGINS_ENV, raising=False)
    monkeypatch.setattr(desktop, "_SPAWN_BEARER", None)

    async def _run_commit(
        commit_extra: dict[str, Any], *, abort: bool = False
    ) -> serve_reload.HandoffCommitHandle | None:
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
        sock_path = Path(raw_dir) / "c.sock"
        if len(os.fsencode(str(sock_path))) > 96:
            serve_reload._remove_handoff_control_dir(Path(raw_dir))
            raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108
            sock_path = Path(raw_dir) / "c.sock"
        ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            ctrl.bind(str(sock_path))
            ctrl.listen(2)
            master.bind(("127.0.0.1", 0))
            master.listen(4)
            port = int(master.getsockname()[1])
            bootstrap.bind(("127.0.0.1", 0))
            bootstrap.listen(4)
            inc_owner = handoff.ListenerOwner(object(), servers=[], listener=master)
            succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)
            token = "claimed-commit-token"

            def _predecessor() -> None:
                conn, _ = ctrl.accept()
                try:
                    raw = handoff.recv_control_frame(conn)
                    assert json.loads(raw.decode())["op"] == "ready"
                    if abort:
                        handoff.send_control_frame(
                            conn, json.dumps({"op": "abort", "reason": "pre-commit abort"}).encode()
                        )
                        return
                    handoff.send_control_frame(
                        conn, json.dumps({"op": "commit_fd", "token": token}).encode()
                    )
                    frame = {
                        "op": "commit",
                        "token": token,
                        "listener_ino": inc_owner.listener_ino,
                        "host": "127.0.0.1",
                        "port": port,
                        "from_pid": os.getpid(),
                        **commit_extra,
                    }
                    inc_owner.pass_control(conn, json.dumps(frame).encode())
                    ack = json.loads(handoff.recv_control_frame(conn).decode())
                    assert ack["op"] == "ack"
                finally:
                    conn.close()

            pred = threading.Thread(target=_predecessor, daemon=True)
            pred.start()
            succ_app = SimpleNamespace(
                state=SimpleNamespace(listener_owner=succ_owner, instance_id="succ-claimed")
            )
            env = serve_reload.SuccessorHandoffEnv(
                socket_path=sock_path,
                token=token,
                host="127.0.0.1",
                port=port,
                listener_ino=inc_owner.listener_ino,
                predecessor_pid=os.getpid(),
            )
            try:
                if abort:
                    with pytest.raises(serve_reload.HandoffAborted, match="pre-commit abort"):
                        await serve_reload.await_successor_handoff_commit(succ_app, env)
                    pred.join(timeout=3.0)
                    return None
                handle = await serve_reload.await_successor_handoff_commit(succ_app, env)
                handle.send_ack()
                pred.join(timeout=3.0)
                return handle
            finally:
                inc_owner.close_master()
                succ_owner.close_master()
        finally:
            ctrl.close()
            master.close()
            bootstrap.close()
            serve_reload._remove_handoff_control_dir(Path(raw_dir))

    async def scenario() -> None:
        secret_key = "incumbent-secret-claim-key-0123456789abcdef"
        app_origin = "http://localhost:5187"

        # 1. Pre-COMMIT abort leaves _CLAIMED unset.
        monkeypatch.setattr(desktop, "_CLAIMED", None)
        assert await _run_commit({}, abort=True) is None
        assert desktop._CLAIMED is None

        # 2. Backward compatibility: omitted claimed_desktop leaves plane unclaimed.
        monkeypatch.setattr(desktop, "_CLAIMED", None)
        handle_compat = await _run_commit({})
        assert handle_compat is not None
        assert handle_compat.claimed_desktop_restored is False
        assert desktop._CLAIMED is None

        # 3. Fail-closed negative payloads (never log secret key).
        bad_payloads: tuple[Any, ...] = (
            "not-a-dict",
            {"key": "", "origins": []},
            {"key": "has space in key 12345", "origins": []},
            {"key": "short", "origins": []},
            {"key": secret_key, "origins": ["null"]},
            {"key": secret_key, "origins": ["*"]},
            {"key": secret_key, "origins": "http://localhost:5187"},
            {"key": secret_key, "origins": None},
        )
        with caplog.at_level(logging.DEBUG):
            for bad in bad_payloads:
                monkeypatch.setattr(desktop, "_CLAIMED", None)
                handle_bad = await _run_commit({"claimed_desktop": bad})
                assert handle_bad is not None
                assert handle_bad.claimed_desktop_restored is False, f"accepted {bad!r}"
                assert desktop._CLAIMED is None

            # 4. Env-governed successor ignores claimed_desktop.
            monkeypatch.setattr(desktop, "_CLAIMED", None)
            monkeypatch.setenv(desktop.TOKEN_ENV, "env-bearer-0123456789abcdef")
            handle_env = await _run_commit(
                {"claimed_desktop": {"key": secret_key, "origins": [app_origin]}}
            )
            assert handle_env is not None
            assert handle_env.claimed_desktop_restored is False
            assert desktop._CLAIMED is None
            assert desktop.desktop_posture().token == "env-bearer-0123456789abcdef"
            monkeypatch.delenv(desktop.TOKEN_ENV, raising=False)

            # 5. Happy path: restores _CLAIMED, no secret on handle, real HTTP 200 & 409,
            #    record publishes desktop=True + incumbent claim_key, secret never logged.
            monkeypatch.setattr(desktop, "_CLAIMED", None)
            handle_ok = await _run_commit(
                {"claimed_desktop": {"key": secret_key, "origins": [app_origin]}}
            )
            assert handle_ok is not None
            assert handle_ok.claimed_desktop_restored is True
            assert secret_key not in repr(handle_ok)
            assert secret_key not in repr(vars(handle_ok))

            record = serve_registry.build_record(
                instance_id="succ-claimed",
                announced=("127.0.0.1", 1111),
                handoff_from_pid=os.getpid(),
            )
            assert record.desktop is True
            assert record.claim_key == secret_key

            http_app = FastAPI()
            http_app.include_router(settings_routes.router)
            http_app.include_router(desktop_claim.router)
            http_app.state.config_manager = ConfigManager(tmp_path)
            http_app.state.instance_id = "succ-claimed"
            http_app.state.serve_record = record
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_app), base_url="http://localhost"
            ) as client:
                ok_resp = await client.get(
                    "/v1/settings",
                    headers={"Authorization": f"Bearer {secret_key}", "Origin": app_origin},
                )
                assert ok_resp.status_code == 200
                second_claim = await client.post(
                    "/v1/desktop/claim",
                    headers={"Authorization": f"Bearer {secret_key}"},
                )
                assert second_claim.status_code == 409

        messages = "\n".join(r.getMessage() for r in caplog.records) + caplog.text
        assert secret_key not in messages

    try:
        asyncio.run(scenario())
    finally:
        monkeypatch.setattr(desktop, "_CLAIMED", None)


@POSIX_ONLY
def test_live_claimed_daemon_ready_successor_handoff_preserves_bearer_with_zero_503s(
    tmp_path: Path,
) -> None:
    """Real multi-process TCP rollover of a CLAIMED standalone daemon: zero 503/401s."""
    port = _free_loopback_port()
    gen_b = tmp_path / "gen-b"
    _write_generation_wrapper(gen_b, python_exe=sys.executable)

    env = _isolated_serve_env(tmp_path, install_root=gen_b)
    cfg = Path(env["LOCAL_OPERATOR_CONFIG_DIR"])
    app_origin = "http://localhost:5187"
    tracked_pids: set[int] = set()
    proc_a = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "local_operator.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    tracked_pids.add(proc_a.pid)

    stop_hammer = threading.Event()
    auth_probes: list[tuple[str, int | None, str]] = []
    lock = threading.Lock()
    hammer_thread: threading.Thread | None = None
    try:
        health_a = _wait_health(
            port,
            predicate=lambda r: (
                r.get("pid") == proc_a.pid
                and r.get("rolling_reload_contract") == serve_reload.ROLLING_CONTRACT
            ),
            timeout_s=45.0,
        )
        instance_a = str(health_a["instance_id"])

        # Read incumbent's serve record and claim it like Desktop does.
        recs_a = [r for r, st in serve_registry.scan(cfg, reap=False) if st == "live"]
        assert len(recs_a) == 1 and recs_a[0].pid == proc_a.pid
        assert recs_a[0].desktop is False
        incumbent_key = recs_a[0].claim_key
        assert len(incumbent_key) >= 32

        claim_status, claim_body = _http_request_json(
            port,
            "POST",
            "/v1/desktop/claim",
            headers={"Authorization": f"Bearer {incumbent_key}"},
            body={"origins": [app_origin]},
        )
        assert claim_status == 200, claim_body

        auth_headers = {"Authorization": f"Bearer {incumbent_key}", "Origin": app_origin}
        st_before, _ = _http_request_json(port, "GET", "/v1/settings", headers=auth_headers)
        assert st_before == 200

        # Hammer authenticated /v1/settings at 20 Hz across the real SIGUSR1 rollover.
        def _hammer() -> None:
            while not stop_hammer.is_set():
                try:
                    status, _ = _http_request_json(
                        port, "GET", "/v1/settings", headers=auth_headers, timeout=5.0
                    )
                    with lock:
                        auth_probes.append(("/v1/settings", status, ""))
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        auth_probes.append(("/v1/settings", None, repr(exc)))
                stop_hammer.wait(0.05)

        hammer_thread = threading.Thread(target=_hammer, name="claimed-20hz-hammer", daemon=True)
        hammer_thread.start()
        time.sleep(0.25)

        os.kill(proc_a.pid, cast(int, serve_reload.RELOAD_SIGNAL))
        health_b = _wait_health(
            port,
            predicate=lambda r: (
                isinstance(r.get("pid"), int)
                and r.get("pid") != proc_a.pid
                and r.get("instance_id") != instance_a
            ),
            timeout_s=45.0,
        )
        pid_b = int(health_b["pid"])
        tracked_pids.add(pid_b)
        assert proc_a.wait(timeout=15.0) == 0

        # Give the hammer several post-cutover requests against successor B.
        time.sleep(0.35)
        stop_hammer.set()
        hammer_thread.join(timeout=5.0)

        with lock:
            snapshot = list(auth_probes)
        assert len(snapshot) >= 10
        bad = [row for row in snapshot if row[1] != 200]
        assert bad == [], f"authenticated desktop requests failed during rollover: {bad[:5]}"

        # Successor record publishes desktop=True + incumbent claim_key + handoff_from_pid.
        recs_b = [r for r, st in serve_registry.scan(cfg, reap=False) if st == "live"]
        assert [r.pid for r in recs_b] == [pid_b]
        assert recs_b[0].desktop is True
        assert recs_b[0].claim_key == incumbent_key
        assert recs_b[0].handoff_from_pid == proc_a.pid

        # Second claim on successor B is refused with 409 (one-way latch preserved).
        second_status, _ = _http_request_json(
            port,
            "POST",
            "/v1/desktop/claim",
            headers={"Authorization": f"Bearer {incumbent_key}"},
        )
        assert second_status == 409
    finally:
        stop_hammer.set()
        if hammer_thread is not None and hammer_thread.is_alive():
            hammer_thread.join(timeout=3.0)
        try:
            for rec, _ in serve_registry.scan(cfg, reap=False):
                tracked_pids.add(rec.pid)
        except Exception:  # noqa: BLE001
            pass
        _reap_pids(tracked_pids)
        for stream in (proc_a.stdout, proc_a.stderr):
            if stream is not None:
                stream.close()


@POSIX_ONLY
def test_ready_successor_prewarm_before_ready_post_cutover_ordering_and_gate_preservation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pre-READY warm runs before READY; post-cutover seeds hot IDs first, refreshes off-loop,
    and holds ``boot_side_tasks_gate`` until ``await_handoff_warm_settled`` settles."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))

    orig_resolved = serve_app_mod.desktop_sessions.resolved_off_loop

    async def scenario(*, fail_activation_before_coordinator: bool) -> None:
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
        sock_path = Path(raw_dir) / "c.sock"
        if len(os.fsencode(str(sock_path))) > 96:
            serve_reload._remove_handoff_control_dir(Path(raw_dir))
            raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108
            sock_path = Path(raw_dir) / "c.sock"
        ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        master = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        events: list[str] = []
        refresh_threads: list[int] = []
        handoff_settle_release = asyncio.Event()
        handoff_wait_entered = asyncio.Event()
        side_task_entered = asyncio.Event()
        loop_thread = threading.get_ident()
        try:
            ctrl.bind(str(sock_path))
            ctrl.listen(2)
            master.bind(("127.0.0.1", 0))
            master.listen(4)
            port = int(master.getsockname()[1])
            bootstrap.bind(("127.0.0.1", 0))
            bootstrap.listen(4)
            inc_owner = handoff.ListenerOwner(object(), servers=[], listener=master)
            succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)
            token = f"order-tok-{fail_activation_before_coordinator}"

            def _predecessor() -> None:
                conn, _ = ctrl.accept()
                try:
                    raw = handoff.recv_control_frame(conn)
                    assert json.loads(raw.decode())["op"] == "ready"
                    events.append("ready_received")
                    handoff.send_control_frame(
                        conn, json.dumps({"op": "commit_fd", "token": token}).encode()
                    )
                    commit_frame = json.dumps(
                        {
                            "op": "commit",
                            "token": token,
                            "listener_ino": inc_owner.listener_ino,
                            "host": "127.0.0.1",
                            "port": port,
                            "from_pid": os.getpid(),
                            "hot_session_ids": ["22222222-2222-2222-2222-222222222222"],
                        }
                    ).encode()
                    inc_owner.pass_control(conn, commit_frame)
                    ack = json.loads(handoff.recv_control_frame(conn).decode())
                    assert ack["op"] == "ack"
                finally:
                    conn.close()

            pred = threading.Thread(target=_predecessor, daemon=True)
            pred.start()

            monkeypatch.setenv(serve_reload.HANDOFF_SOCKET_ENV, str(sock_path))
            monkeypatch.setenv(serve_reload.HANDOFF_TOKEN_ENV, token)
            monkeypatch.setenv(serve_reload.HANDOFF_HOST_ENV, "127.0.0.1")
            monkeypatch.setenv(serve_reload.HANDOFF_PORT_ENV, str(port))
            monkeypatch.setenv(serve_reload.HANDOFF_INO_ENV, inc_owner.listener_ino)
            monkeypatch.setenv(serve_reload.HANDOFF_PREDECESSOR_PID_ENV, str(os.getpid()))

            # Spy on _prewarm_ready_successor to assert it completes BEFORE READY.
            async def _spy_prewarm(*_a: Any, **_kw: Any) -> frozenset[str]:
                events.append("pre_ready_warm")
                return frozenset(
                    {
                        "binding_cache",
                        "dispatch",
                        "cold_open_imports",
                        "model_catalogue",
                        "ssl",
                        "tokenizer",
                        "agent_avatar",
                    }
                )

            monkeypatch.setattr(serve_app_mod, "_prewarm_ready_successor", _spy_prewarm)

            # Observe when aida_boot_task passes boot_side_tasks_gate.
            from local_operator.aida import activation as aida_activation

            def _spy_human_surface() -> bool:
                events.append("aida_past_gate")
                side_task_entered.set()
                return False

            monkeypatch.setattr(aida_activation, "human_surface_present", _spy_human_surface)

            # Spy on AgentRegistry.refresh_now and SchedulerService.load_all_agent_schedules.
            orig_refresh = AgentRegistry.refresh_now

            def _spy_refresh(self_reg: Any) -> None:
                refresh_threads.append(threading.get_ident())
                events.append("refresh_now")
                orig_refresh(self_reg)

            monkeypatch.setattr(AgentRegistry, "refresh_now", _spy_refresh)

            from local_operator.scheduler_service import SchedulerService

            orig_load_sched = SchedulerService.load_all_agent_schedules

            async def _spy_load_sched(self_sched: Any) -> None:
                events.append("load_all_agent_schedules")
                await orig_load_sched(self_sched)

            monkeypatch.setattr(SchedulerService, "load_all_agent_schedules", _spy_load_sched)

            async def _spy_desktop_sessions(app_arg: Any) -> Any:
                await orig_resolved(app_arg)

                class _PoolStub:
                    def seed_prewarm_handoff(self, ids: Any) -> int:
                        events.append("seed_prewarm_handoff")
                        return len(tuple(ids))

                    async def await_handoff_warm_settled(
                        self, timeout: float | None = None
                    ) -> bool:
                        events.append("await_handoff_warm_settled")
                        handoff_wait_entered.set()
                        try:
                            await asyncio.wait_for(
                                handoff_settle_release.wait(), timeout=timeout or 5.0
                            )
                            return True
                        except asyncio.TimeoutError:
                            return False

                    async def close(self) -> None:
                        pass

                def _pool_for(a: Any) -> Any:
                    pool = getattr(a.state, "desktop_sessions", None)
                    if pool is None:
                        pool = _PoolStub()
                        a.state.desktop_sessions = pool
                    return pool

                return SimpleNamespace(
                    pool_for=_pool_for,
                    arm_boot_handoff_prewarm=lambda _a: (),
                    arm_boot_listed_facade_prewarm=lambda *_a, **_kw: asyncio.sleep(0, result=0),
                )

            monkeypatch.setattr(
                serve_app_mod,
                "desktop_sessions",
                SimpleNamespace(resolved_off_loop=_spy_desktop_sessions),
            )

            test_app = FastAPI(lifespan=serve_app_mod.lifespan)
            test_app.state.listener_owner = succ_owner
            cm = test_app.router.lifespan_context(test_app)
            await cm.__aenter__()
            try:
                if fail_activation_before_coordinator and test_app.state.hub_sync is not None:

                    def _boom_hub_end() -> None:
                        raise RuntimeError("simulated hub end_reload failure")

                    monkeypatch.setattr(test_app.state.hub_sync, "end_reload", _boom_hub_end)

                loop = asyncio.get_running_loop()
                srv = await loop.create_server(asyncio.Protocol, sock=bootstrap)
                try:
                    pred.join(timeout=3.0)
                    if fail_activation_before_coordinator:
                        # Gate MUST still be released via finally fallback when activation
                        # fails before boot_warmup_task is created (no deadlock).
                        await asyncio.wait_for(side_task_entered.wait(), timeout=5.0)
                        assert "seed_prewarm_handoff" in events
                        assert test_app.state.boot_warmup_task is None
                    else:
                        # Wait until _boot_warmup_coordinator reaches await_handoff_warm_settled.
                        await asyncio.wait_for(handoff_wait_entered.wait(), timeout=5.0)
                        # Give loop turns to prove boot_side_tasks_gate is STILL held!
                        await asyncio.sleep(0.05)
                        assert (
                            not side_task_entered.is_set()
                        ), "boot_side_tasks_gate released prematurely before handoff warm settled"
                        # SSL prewarm task was skipped because "ssl" completed pre-READY.
                        assert test_app.state.boot_ssl_prewarm_task is None

                        # Release handoff warm -> boot_side_tasks_gate now opens.
                        handoff_settle_release.set()
                        await asyncio.wait_for(side_task_entered.wait(), timeout=5.0)

                        # Verify exact ordering:
                        # pre_ready_warm < ready_received < seed_prewarm_handoff
                        # < refresh_now < load_all_agent_schedules < await_handoff_warm_settled
                        # < aida_past_gate
                        assert events.index("pre_ready_warm") < events.index("ready_received")
                        assert events.index("seed_prewarm_handoff") < events.index("refresh_now")
                        assert events.index("refresh_now") < events.index(
                            "load_all_agent_schedules"
                        )
                        assert events.index("await_handoff_warm_settled") < events.index(
                            "aida_past_gate"
                        )
                        assert refresh_threads and all(
                            tid != loop_thread for tid in refresh_threads
                        ), "AgentRegistry.refresh_now must run off the event loop thread"
                finally:
                    handoff_settle_release.set()
                    srv.close()
                    await srv.wait_closed()
            finally:
                handoff_settle_release.set()
                await cm.__aexit__(None, None, None)
                inc_owner.close_master()
                succ_owner.close_master()
        finally:
            ctrl.close()
            master.close()
            bootstrap.close()
            serve_reload._remove_handoff_control_dir(Path(raw_dir))

    asyncio.run(scenario(fail_activation_before_coordinator=False))
    asyncio.run(scenario(fail_activation_before_coordinator=True))


@POSIX_ONLY
def test_ready_successor_cancel_mid_prewarm_tears_down_all_resources_without_boot_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MAJOR-3 regression: cancelling lifespan mid-prewarm cleans up all resources cleanly."""
    from local_operator.server.utils.event_broker import EventBroker

    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))

    async def scenario() -> None:
        bootstrap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bootstrap.bind(("127.0.0.1", 0))
        bootstrap.listen(4)
        succ_owner = handoff.ListenerOwner(object(), servers=[], listener=bootstrap)

        prewarm_entered = asyncio.Event()
        boot_errors: list[tuple[Any, str]] = []
        broker_closed: list[bool] = []
        hub_pool_unbound: list[bool] = []

        async def _blocking_prewarm(*_a: Any, **_kw: Any) -> frozenset[str]:
            prewarm_entered.set()
            await asyncio.Event().wait()
            return frozenset()

        orig_broker_close = EventBroker.close

        def _spy_broker_close(self_broker: Any) -> None:
            broker_closed.append(True)
            orig_broker_close(self_broker)

        from local_operator.team_bridge import http_pool as team_bridge_http_pool

        orig_unbind = team_bridge_http_pool.unbind_hub_pool

        async def _spy_unbind() -> None:
            hub_pool_unbound.append(True)
            await orig_unbind()

        monkeypatch.setattr(serve_app_mod, "_prewarm_ready_successor", _blocking_prewarm)
        monkeypatch.setattr(
            serve_reload,
            "report_successor_boot_error",
            lambda h, reason: boot_errors.append((h, reason)),
        )
        monkeypatch.setattr(EventBroker, "close", _spy_broker_close)
        monkeypatch.setattr(team_bridge_http_pool, "unbind_hub_pool", _spy_unbind)

        monkeypatch.setenv(serve_reload.HANDOFF_SOCKET_ENV, str(tmp_path / "unused.sock"))
        monkeypatch.setenv(serve_reload.HANDOFF_TOKEN_ENV, "cancel-mid-prewarm-token")
        monkeypatch.setenv(serve_reload.HANDOFF_HOST_ENV, "127.0.0.1")
        monkeypatch.setenv(serve_reload.HANDOFF_PORT_ENV, "1111")
        monkeypatch.setenv(serve_reload.HANDOFF_INO_ENV, succ_owner.listener_ino)
        monkeypatch.setenv(serve_reload.HANDOFF_PREDECESSOR_PID_ENV, str(os.getpid()))

        test_app = FastAPI(lifespan=serve_app_mod.lifespan)
        test_app.state.listener_owner = succ_owner
        cm = test_app.router.lifespan_context(test_app)
        enter_task = asyncio.create_task(cm.__aenter__())
        try:
            await asyncio.wait_for(prewarm_entered.wait(), timeout=15.0)
            captured_executors = test_app.state.executors
            assert captured_executors is not None
            enter_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(enter_task, timeout=10.0)

            # Clean cancellation must NOT report a boot error to the predecessor.
            assert boot_errors == []
            # All boot tasks must be cancelled and reaped.
            assert test_app.state.aida_boot_task.done()
            assert test_app.state.librarian_boot_task.done()
            assert test_app.state.bridge_connector_boot_task.done()
            # Scheduler, hub_sync, event_broker, hub_pool, and executors must all be torn down.
            assert not test_app.state.scheduler_service.scheduler.running
            assert test_app.state.hub_sync is None
            assert broker_closed == [True]
            assert hub_pool_unbound == [True]
            assert test_app.state.executors is None
            assert captured_executors.interactive._shutdown is True
            assert captured_executors.background._shutdown is True
            assert test_app.state.default_executor is None
        finally:
            if not enter_task.done():
                enter_task.cancel()
                await asyncio.gather(enter_task, return_exceptions=True)
            succ_owner.close_master()
            bootstrap.close()

    asyncio.run(scenario())
