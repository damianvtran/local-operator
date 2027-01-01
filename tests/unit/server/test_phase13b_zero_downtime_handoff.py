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
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator import service_handoff as handoff
from local_operator.server import desktop
from local_operator.server import registry as serve_registry
from local_operator.server import reload as serve_reload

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


def _make_fake_venv(root: Path) -> Path:
    interp = root / "bin" / "python3"
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interp.chmod(0o755)
    return interp


def test_verified_health_receipt_validation_is_fail_closed(tmp_path: Path) -> None:
    gen = tmp_path / "gen-1"
    root = gen / "tools" / "local-operator"
    interp = _make_fake_venv(root)
    receipt = root / ".verified"

    assert serve_reload.has_verified_health_receipt(root, interp) is False

    # Valid receipt under install root
    receipt.write_text(
        json.dumps({"ok": True, "install_root": str(root), "interpreter": str(interp)}),
        encoding="utf-8",
    )
    assert serve_reload.has_verified_health_receipt(root, interp) is True

    # Non-ok / check_server=False / wrong root / corrupt JSON all fail closed
    for bad in (
        json.dumps({"ok": False, "install_root": str(root)}),
        json.dumps({"ok": True, "check_server": False, "install_root": str(root)}),
        json.dumps({"ok": True, "install_root": str(tmp_path / "other")}),
        json.dumps({"ok": True, "interpreter": str(tmp_path / "other-python")}),
        "{not json",
    ):
        receipt.write_text(bad, encoding="utf-8")
        assert serve_reload.has_verified_health_receipt(root, interp) is False

    # Generation-level receipt (<gen>/.verified) also accepted when valid
    receipt.unlink()
    (gen / ".verified").write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert serve_reload.has_verified_health_receipt(root, interp) is True


def test_inplace_execve_skips_smoke_when_verified_receipt_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gen_root = tmp_path / "gen-verified" / "tools" / "local-operator"
    interp = _make_fake_venv(gen_root)
    (gen_root / ".verified").write_text(
        json.dumps({"ok": True, "install_root": str(gen_root), "interpreter": str(interp)}),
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
