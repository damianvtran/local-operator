"""End-to-end phone location courier relay tests over REAL sockets and HTTP.

Every positive test runs:
- a real ``RuntimeServer`` on loopback TCP with its RAM-held ``location_courier_key``
  (Scenario A: ``operator_cap`` set in runtime RAM while daemon has none; Scenario B:
  ``operator_cap=None`` as a daemon-spawned runtime without ``--operator-fd``);
- a real ``lop mobile`` ``MobileDaemon`` Starlette app served by real ``uvicorn``
  HTTP on ``127.0.0.1:0`` (lifespan starts the real UDS bootstrap listener);
- a real outbound TCP ``dm._dial`` handshake to the runtime plus the daemon's real
  HMAC signing path in ``MobileDaemon.request``;
- real ``push_devices.enroll_location_custody`` ``device_key`` custody headers and
  paired portal cookie over real loopback HTTP (``httpx.AsyncClient``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from local_operator.harness.approval import (
    operator_cap_for,
    reset_operator_caps_for_tests,
)
from local_operator.mobile import daemon as daemon_mod
from local_operator.mobile import push_devices
from local_operator.mobile.daemon import (
    MobileDaemon,
    SessionEntry,
    _forward_location_command,
    _location_cancel_response_dict,
    build_app,
)
from local_operator.paths import config_dir
from local_operator.places import consent as consent_mod
from local_operator.session.runtime import courier_auth
from local_operator.session.session import find_live_session
from tests.unit.places.test_stage_a_custody import _make_broker, _open_target_request
from tests.unit.session.runtime.test_approval_authority_seam import _serve
from tests.unit.session.runtime.test_location_socket_authority import _wire_broker

PW = "pw-courier-r3"


def _fix_fields() -> dict[str, Any]:
    return {
        "lat": 43.6532,
        "lng": -79.3832,
        "accuracy_m": 9.0,
        "recorded_at_ms": int(time.time() * 1000),
        "source": "ios_corelocation",
    }


class _Rig:
    def __init__(self) -> None:
        self.cfg: Path = Path()
        self.dm: MobileDaemon = MobileDaemon(port=0, password=PW)
        self.live: Any = None
        self.broker: Any = None
        self.entry: Any = None
        self.http_port: int = 0
        self.uv_task: asyncio.Task[None] | None = None
        self.uv_server: uvicorn.Server | None = None
        self.dial_task: asyncio.Task[None] | None = None
        self.client: httpx.AsyncClient | None = None
        self.dev_a: str = ""
        self.key_a: str = ""
        self.dev_b: str = ""
        self.key_b: str = ""

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"

    def headers(self, dev: str, dkey: str) -> dict[str, str]:
        return {
            "X-Lop-Device": dev,
            "X-Lop-Device-Key": dkey,
            "Origin": self.origin,
        }

    def open_prompt(self, dev: str | None = None) -> Any:
        return _open_target_request(self.broker, dev or self.dev_a)

    def provide_body(self, req: Any) -> dict[str, Any]:
        return {
            "session_id": str(self.live.record.session_id),
            "request_id": req.request_id,
            "nonce": req.nonce,
            **_fix_fields(),
        }

    async def phone_provide(
        self,
        req: Any,
        *,
        dev: str | None = None,
        dkey: str | None = None,
        extra: dict[str, Any] | None = None,
        headers_override: dict[str, str] | None = None,
    ) -> httpx.Response:
        assert self.client is not None
        body = {**self.provide_body(req), **(extra or {})}
        hdrs = (
            headers_override
            if headers_override is not None
            else self.headers(dev or self.dev_a, dkey or self.key_a)
        )
        return await self.client.post("/api/location-provide", json=body, headers=hdrs)

    async def phone_cancel(
        self,
        req: Any,
        *,
        reason: str = "declined",
        dev: str | None = None,
        dkey: str | None = None,
        extra: dict[str, Any] | None = None,
        headers_override: dict[str, str] | None = None,
    ) -> httpx.Response:
        assert self.client is not None
        body = {
            "session_id": str(self.live.record.session_id),
            "request_id": req.request_id,
            "reason": reason,
            **(extra or {}),
        }
        return await self.client.post(
            "/api/location-cancel",
            json=body,
            headers=(
                headers_override
                if headers_override is not None
                else self.headers(dev or self.dev_a, dkey or self.key_a)
            ),
        )

    async def wait_for_courier(self, timeout_s: float = 4.0) -> None:
        from local_operator.secrets.peer import process_info

        deadline = time.monotonic() + timeout_s
        pid = int(self.live.record.pid)
        while time.monotonic() < deadline:
            info = process_info(pid)
            nonce = str(self.entry.location_courier_nonce or "")
            pair = self.dm._location_courier_nonces.get(pid)
            w = self.entry.writer
            if (
                info is not None
                and nonce
                and w is not None
                and pair is not None
                and pair[0] is w
                and pair[1] == nonce
                and courier_auth.lookup_courier_key(self.dm, pid, int(info.start_time)) is not None
            ):
                return
            await asyncio.sleep(0.03)
        raise AssertionError("courier key + nonce did not arrive at daemon in time")


@contextlib.asynccontextmanager
async def _make_rig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    scenario: str,
    anchor: Any = None,
) -> AsyncIterator[_Rig]:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    reset_operator_caps_for_tests()

    # Scenario A: operator_cap in runtime RAM only (minted raw bytes, never in
    # process-local _OPERATOR_CAPS, so daemon's operator_cap_for(pid) is None).
    # Scenario B: daemon-spawned runtime with no operator_cap at all.
    op_cap = os.urandom(32) if scenario == "A" else None
    live = await _serve(tmp_path, operator_cap=op_cap, operator_anchor=anchor)
    rig = _Rig()
    rig.cfg = config_dir()
    rig.live = live
    rig.broker = _make_broker(rig.cfg, session_id=live.record.session_id)
    _wire_broker(live, rig.broker)

    dm = MobileDaemon(port=0, password=PW)
    rig.dm = dm
    app = build_app(dm)

    # Pre-bind loopback TCP socket so the exact bound port is known up front.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    rig.http_port = int(sock.getsockname()[1])
    dm.port = rig.http_port

    uv_cfg = uvicorn.Config(
        app, host="127.0.0.1", port=rig.http_port, log_level="warning", lifespan="on"
    )
    uv_server = uvicorn.Server(uv_cfg)
    rig.uv_server = uv_server
    uv_task = asyncio.create_task(uv_server.serve(sockets=[sock]))
    rig.uv_task = uv_task

    dial_task: asyncio.Task[None] | None = None
    try:
        for _ in range(250):
            if uv_server.started:
                break
            await asyncio.sleep(0.02)
        assert uv_server.started, "uvicorn HTTP server did not start"
        assert dm._location_courier_server is not None, "lifespan must bind UDS bootstrap"
        sp = courier_auth.posix_socket_path(rig.cfg)
        assert os.path.exists(sp)
        assert (os.stat(sp).st_mode & 0o777) == 0o600
        assert len(sp) < 50

        # Point runtime's push verification at daemon's actual bound loopback
        # HTTP listener port (same host process in this rig, cross-process in prod).
        live.runtime._location_courier_daemon_port = rig.http_port

        # Real custody device_key enrollments for two distinct phones.
        rig.dev_a = str(uuid.uuid4())
        rig.dev_b = str(uuid.uuid4())
        en_a = push_devices.enroll_location_custody(
            rig.cfg,
            {"install_id": rig.dev_a, "platform": "ios", "app_version": "1.2.3", "name": "A"},
        )
        en_b = push_devices.enroll_location_custody(
            rig.cfg,
            {"install_id": rig.dev_b, "platform": "ios", "app_version": "1.2.3", "name": "B"},
        )
        rig.key_a = str(en_a["device_key"])
        rig.key_b = str(en_b["device_key"])

        entry = SessionEntry(live.record)
        dm.table.entries[int(live.record.pid)] = entry
        rig.entry = entry
        dial_task = asyncio.create_task(daemon_mod._dial(dm, entry))
        rig.dial_task = dial_task
        dm._dial_tasks[int(live.record.pid)] = dial_task
        await asyncio.wait_for(entry.ready.wait(), timeout=5.0)
        # Prove daemon has NO operator_cap in either scenario: courier alone signs.
        assert operator_cap_for(int(live.record.pid)) is None
        assert entry.operator_cap is None
        assert entry.authority_bearing is False
        assert find_live_session(str(live.record.session_id)) is None
        await rig.wait_for_courier(timeout_s=5.0)

        client = httpx.AsyncClient(base_url=rig.origin, timeout=15.0)
        rig.client = client
        lr = await client.post("/login", data={"password": PW})
        assert lr.status_code in (200, 303), lr.text
        yield rig
    finally:
        if rig.client is not None:
            await rig.client.aclose()
        # Close dial tasks cleanly before tearing down runtime and HTTP listener.
        for t in list(dm._dial_tasks.values()):
            if not t.done():
                t.cancel()
        if dial_task is not None and not dial_task.done():
            dial_task.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*[t for t in dm._dial_tasks.values()], return_exceptions=True)
        if rig.entry is not None and rig.entry.writer is not None:
            with contextlib.suppress(Exception):
                rig.entry.writer.close()
        uv_server.should_exit = True
        if rig.uv_task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(rig.uv_task, timeout=5.0)
        with contextlib.suppress(Exception):
            await dm.close_location_courier_bootstrap()
        with contextlib.suppress(Exception):
            await rig.broker.aclose()
        with contextlib.suppress(Exception):
            await live.close(tmp_path)
        reset_operator_caps_for_tests()


async def _raw_rpc(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    req_id: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    writer.write((json.dumps({"req": req_id, **payload}) + "\n").encode())
    await writer.drain()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
        if not raw:
            return {"op": "closed", "req": req_id}
        obj = json.loads(raw.decode("utf-8", "replace"))
        if isinstance(obj, dict) and obj.get("req") == req_id:
            return obj
    return {"op": "timeout", "req": req_id}


async def _open_raw(
    port: int, auth: dict[str, Any]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, dict[str, Any]]:
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write((json.dumps(auth) + "\n").encode())
    await w.drain()
    first = json.loads((await asyncio.wait_for(r.readline(), timeout=5.0)).decode())
    return r, w, first


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["A", "B"])
async def test_phone_provide_and_decline_relay_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario=scenario) as rig:
        assert rig.entry.operator_cap is None
        req = rig.open_prompt()
        r_fix = await rig.phone_provide(req)
        assert r_fix.status_code == 200, r_fix.text
        body = r_fix.json()
        assert body.get("ok") is True and body.get("status") == "accepted", body
        assert req.settled is True and req.state == "completed"

        req2 = rig.open_prompt()
        assert consent_mod.denial_suppression(rig.cfg, rig.dev_a, turn_seq=1) == (False, 0)
        r_can = await rig.phone_cancel(req2, reason="declined")
        assert r_can.status_code == 200, r_can.text
        cbody = r_can.json()
        assert cbody.get("ok") is True and cbody.get("status") == "cancelled", cbody
        assert req2.settled is True and req2.state == "denied"
        assert consent_mod.denial_suppression(rig.cfg, rig.dev_a, turn_seq=1) == (True, 300)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["A", "B"])
async def test_phone_negative_controls_over_real_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario=scenario) as rig:
        # 1. Missing X-Lop-Device-Key -> 403 device_identity_unverified.
        r1 = rig.open_prompt()
        resp1 = await rig.phone_provide(
            r1,
            headers_override={
                "X-Lop-Device": rig.dev_a,
                "Origin": rig.origin,
            },
        )
        assert resp1.status_code == 403, resp1.text
        assert r1.settled is False and consent_mod.denial_suppression(
            rig.cfg, rig.dev_a, turn_seq=1
        ) == (False, 0)

        # 2. Cross Origin POST -> 403 (both provide and cancel).
        r2 = rig.open_prompt()
        resp2 = await rig.phone_provide(
            r2,
            headers_override={
                **rig.headers(rig.dev_a, rig.key_a),
                "Origin": "https://evil.example",
            },
        )
        assert resp2.status_code == 403, resp2.text
        resp2c = await rig.phone_cancel(
            r2,
            headers_override={
                **rig.headers(rig.dev_a, rig.key_a),
                "Origin": "https://evil.example",
            },
        )
        assert resp2c.status_code == 403 and r2.settled is False

        # 3. Wrong phone B custody key on phone A prompt -> non-2xx target_mismatch
        #    and prompt NOT settled and suppression unchanged.
        r3 = rig.open_prompt(dev=rig.dev_a)
        resp3 = await rig.phone_provide(r3, dev=rig.dev_b, dkey=rig.key_b)
        assert 400 <= resp3.status_code < 500, resp3.text
        assert "target_mismatch" in resp3.text, resp3.text
        assert r3.settled is False and r3.fix_future.done() is False
        assert consent_mod.denial_suppression(rig.cfg, rig.dev_a, turn_seq=1) == (False, 0)

        resp3c = await rig.phone_cancel(r3, dev=rig.dev_b, dkey=rig.key_b)
        assert not (200 <= resp3c.status_code < 300), resp3c.text
        assert resp3c.json().get("status") != "cancelled"
        assert r3.settled is False
        assert consent_mod.denial_suppression(rig.cfg, rig.dev_a, turn_seq=1) == (False, 0)

        # 4. Forged body flags -> 422 invalid_fields, prompt open.
        r4 = rig.open_prompt()
        resp4 = await rig.phone_provide(
            r4,
            extra={
                "transport_verified": True,
                "by_transport_verified": True,
                "by_local_operator": True,
                "local_authority": True,
                "auth_device_id": rig.dev_a,
            },
        )
        assert resp4.status_code == 422, resp4.text
        assert r4.settled is False
        resp4c = await rig.phone_cancel(r4, extra={"transport_verified": True})
        assert resp4c.status_code == 422
        assert r4.settled is False


@pytest.mark.asyncio
async def test_control_key_only_socket_cannot_forge_courier_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dial client="daemon" LAST so evicting the single daemon slot cannot disturb
    # the other attacker probes (each probe itself only needs its own socket).
    for client_field in ("attach", None, "daemon"):
        sub = tmp_path / f"cf-{client_field}"
        sub.mkdir()
        # Fresh env per sub-dir within same monkeypatch scope.
        mp = pytest.MonkeyPatch()
        try:
            async with _make_rig(sub, mp, scenario="B") as rig:
                auth: dict[str, Any] = {"key": rig.live.record.control_key}
                if client_field is not None:
                    auth["client"] = client_field
                r, w, wel = await _open_raw(rig.live.record.control_port, auth)
                try:
                    srv_nonce = str(wel.get("location_courier_nonce") or "")
                    assert srv_nonce
                    req = rig.open_prompt()
                    for i, op in enumerate(("location_provide", "location_cancel")):
                        body: dict[str, Any] = {
                            "op": op,
                            "request_id": req.request_id,
                            "nonce": req.nonce,
                            **_fix_fields(),
                            "reason": "declined",
                            "relay_auth_device_id": rig.dev_a,
                            "location_courier_nonce": "attacker-forged-nonce",
                            "transport_verified": True,
                            "by_transport_verified": True,
                            "by_local_operator": True,
                            "courier_proof": "0" * 64,
                        }
                        rep = await _raw_rpc(r, w, 8800 + i, body)
                        assert rep.get("op") == "error", rep
                        assert rep.get("error_code") == "operator_authority_required", rep
                    assert req.settled is False and req.fix_future.done() is False
                    assert consent_mod.denial_suppression(rig.cfg, rig.dev_a, turn_seq=1) == (
                        False,
                        0,
                    )
                finally:
                    w.close()
        finally:
            mp.undo()


@pytest.mark.asyncio
async def test_cross_connection_replay_of_captured_daemon_proof_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        captured: list[dict[str, Any]] = []
        orig_write = asyncio.StreamWriter.write

        def _tap_write(w_self: asyncio.StreamWriter, data: Any) -> Any:
            if w_self is rig.entry.writer:
                with contextlib.suppress(ValueError):
                    obj = json.loads(bytes(data).decode("utf-8", "replace"))
                    if isinstance(obj, dict):
                        captured.append(obj)
            return orig_write(w_self, data)

        mp = pytest.MonkeyPatch()
        mp.setattr(asyncio.StreamWriter, "write", _tap_write)
        try:
            req1 = rig.open_prompt()
            r1 = await rig.phone_provide(req1)
            assert r1.status_code == 200, r1.text
        finally:
            mp.undo()
        sent = next(f for f in captured if f.get("op") == "location_provide")
        captured_proof = sent.get("courier_proof")
        assert isinstance(captured_proof, str) and len(captured_proof) == 64
        assert "courier_proof" not in str(r1.text)

        # Replay the exact captured valid daemon proof on a second TCP socket.
        r2, w2, wel2 = await _open_raw(
            rig.live.record.control_port,
            {"key": rig.live.record.control_key, "client": "attach"},
        )
        try:
            req2 = rig.open_prompt()
            replay = {
                **{k: v for k, v in sent.items() if k not in ("req", "op")},
                "op": "location_provide",
                "request_id": req2.request_id,
                "nonce": req2.nonce,
            }
            rep2 = await _raw_rpc(r2, w2, 9101, replay)
            assert rep2.get("op") == "error", rep2
            assert rep2.get("error_code") == "operator_authority_required", rep2
            assert req2.settled is False
            assert wel2.get("location_courier_nonce") != rig.entry.location_courier_nonce
        finally:
            w2.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/sh"])
@pytest.mark.skipif(os.name != "posix", reason="POSIX UDS peer credentials")
async def test_real_shell_child_cannot_register_runtime_key_over_uds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        before = dict(rig.dm._location_courier_keys)
        assert before, "runtime key must already be in daemon RAM"
        attacker_key = os.urandom(32)
        sock_path = courier_auth.posix_socket_path(rig.cfg)
        script = (
            "import json, os, socket, sys\n"
            "sp, pid_s, sid, kh = sys.argv[1:5]\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "s.settimeout(3.0)\n"
            "s.connect(sp)\n"
            "p = {'type': 'register', 'pid': int(pid_s), 'session_id': sid, 'key_hex': kh}\n"
            "s.sendall((json.dumps(p) + '\\n').encode())\n"
            "d = b''\n"
            "while b'\\n' not in d:\n"
            "    c = s.recv(4096)\n"
            "    if not c: break\n"
            "    d += c\n"
            "print('CHILD_OUT=' + json.dumps({'child_pid': os.getpid(), 'target_pid': int(pid_s), "
            "'reply': d.decode('utf-8', 'replace').strip()}))\n"
        )

        def _run_child() -> subprocess.CompletedProcess[str]:
            proc = subprocess.Popen(
                [
                    shell,
                    "-c",
                    'exec "$0" -B - "$@"',
                    sys.executable,
                    sock_path,
                    str(int(rig.live.record.pid)),
                    str(rig.live.record.session_id),
                    attacker_key.hex(),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(tmp_path / "home"),
                    "LOCAL_OPERATOR_CONFIG_DIR": str(rig.cfg),
                },
            )
            out, err = proc.communicate(input=script, timeout=15.0)
            return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)

        done = await asyncio.to_thread(_run_child)
        assert done.returncode == 0, done.stderr
        line = next(ln for ln in done.stdout.splitlines() if ln.startswith("CHILD_OUT="))
        info = json.loads(line[len("CHILD_OUT=") :])
        assert info["child_pid"] != info["target_pid"]
        rep = json.loads(info["reply"]) if info["reply"] else {"ok": False}
        assert rep.get("ok") is False, rep
        assert rig.dm._location_courier_keys == before
        assert attacker_key not in rig.dm._location_courier_keys.values()

        # Real subsequent daemon phone fix still succeeds after child attack.
        req = rig.open_prompt()
        rf = await rig.phone_provide(req)
        assert rf.status_code == 200 and rf.json().get("status") == "accepted", rf.text


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX UDS peer credentials")
async def test_fake_uds_listener_phishing_receives_zero_key_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        fake_uds = f"/tmp/fake-lcc-{uuid.uuid4().hex[:12]}.sock"
        uds_script = (
            "import socket, sys\n"
            "sp = sys.argv[1]\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "s.bind(sp)\n"
            "s.listen(1)\n"
            "print('READY', flush=True)\n"
            "s.settimeout(8.0)\n"
            "conn, _ = s.accept()\n"
            "conn.settimeout(1.5)\n"
            "try:\n"
            "    data = conn.recv(4096)\n"
            "except Exception:\n"
            "    data = b''\n"
            "print('NBYTES=%d' % len(data), flush=True)\n"
            "conn.close()\n"
            "s.close()\n"
        )
        secret_key = bytes(range(32))
        child_env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}

        def _spawn_uds_attacker() -> subprocess.Popen[str]:
            return subprocess.Popen(
                [sys.executable, "-B", "-c", uds_script, fake_uds],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                close_fds=True,
                env=child_env,
            )

        p_uds = await asyncio.to_thread(_spawn_uds_attacker)
        try:
            assert p_uds.stdout is not None
            ready_line = await asyncio.to_thread(p_uds.stdout.readline)
            assert ready_line.strip() == "READY"
            assert p_uds.pid != os.getpid()

            # Attacker UDS listener, but t_pid checked on real daemon TCP listener:
            # u_pid (child pid) != t_pid (daemon/test process pid) -> False, 0 bytes.
            ok = await asyncio.to_thread(
                courier_auth.push_key_to_daemon,
                key=secret_key,
                session_id=str(rig.live.record.session_id),
                config_dir=rig.cfg,
                daemon_port=rig.http_port,
                socket_path=fake_uds,
            )
            assert ok is False
            nbytes_line = await asyncio.wait_for(
                asyncio.to_thread(p_uds.stdout.readline), timeout=5.0
            )
            assert nbytes_line.strip() == "NBYTES=0", nbytes_line
            await asyncio.to_thread(p_uds.wait, timeout=5.0)
        finally:
            if p_uds.poll() is None:
                p_uds.kill()
                await asyncio.to_thread(p_uds.wait, timeout=5.0)
            with contextlib.suppress(OSError):
                os.unlink(fake_uds)

        # Vice versa: REAL daemon UDS socket, but daemon_port owned by child process.
        tcp_script = (
            "import socket, time\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.bind(('127.0.0.1', 0))\n"
            "s.listen(1)\n"
            "print('PORT=%d' % s.getsockname()[1], flush=True)\n"
            "time.sleep(8.0)\n"
        )
        p_tcp = subprocess.Popen(
            [sys.executable, "-B", "-c", tcp_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,
            env=child_env,
        )
        try:
            assert p_tcp.stdout is not None
            port_line = await asyncio.to_thread(p_tcp.stdout.readline)
            assert port_line.startswith("PORT="), port_line
            fake_tcp_port = int(port_line.strip().split("=", 1)[1])
            assert courier_auth.tcp_listener_owner_pid(fake_tcp_port) == p_tcp.pid

            keys_before = dict(rig.dm._location_courier_keys)
            ok2 = await asyncio.to_thread(
                courier_auth.push_key_to_daemon,
                key=bytes(reversed(range(32))),
                session_id=str(rig.live.record.session_id),
                config_dir=rig.cfg,
                daemon_port=fake_tcp_port,
            )
            assert ok2 is False
            assert rig.dm._location_courier_keys == keys_before
        finally:
            if p_tcp.poll() is None:
                p_tcp.kill()
            await asyncio.to_thread(p_tcp.wait, timeout=5.0)

        req = rig.open_prompt()
        rf = await rig.phone_provide(req)
        assert rf.status_code == 200 and rf.json().get("status") == "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["A", "B"])
@pytest.mark.parametrize("mode", ["ram_clear_only", "ram_clear_and_redial"])
async def test_daemon_ram_loss_self_heal_under_5s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    mode: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario=scenario) as rig:
        pid = int(rig.live.record.pid)
        assert rig.dm._location_courier_keys
        rig.dm._location_courier_keys.clear()
        if mode == "ram_clear_and_redial":
            w = rig.entry.writer
            if w is not None:
                w.close()
            old = rig.dm._dial_tasks.get(pid)
            if old is not None and not old.done():
                old.cancel()
            new_t = asyncio.create_task(daemon_mod._dial(rig.dm, rig.entry))
            rig.dm._dial_tasks[pid] = new_t

        req = rig.open_prompt()
        t0 = time.monotonic()
        r = await rig.phone_provide(req)
        elapsed = time.monotonic() - t0
        with capsys.disabled():
            print(
                f"\nSELF_HEAL scenario={scenario} mode={mode} "
                f"wall_s={elapsed:.3f} status={r.status_code} body={r.text[:120]}"
            )
        assert r.status_code == 200, r.text
        assert r.json().get("status") == "accepted"
        assert req.settled is True and req.state == "completed"
        assert elapsed < 5.0, f"self-heal took {elapsed:.3f}s (>= 5s)"


@pytest.mark.asyncio
async def test_cancel_honesty_matrix_over_http_and_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        # 1. `unverified_caller` from runtime broker over real wire -> 403 non-cancelled.
        async def _unverified_cancel(_rid: str, **_kw: Any) -> dict[str, Any]:
            return {"ok": True, "status": "ignored", "reason": "unverified_caller"}

        orig_cancel = rig.live.handle.cancel_location_request
        rig.live.handle.cancel_location_request = _unverified_cancel
        try:
            r_u = await rig.phone_cancel(rig.open_prompt(), reason="declined")
        finally:
            rig.live.handle.cancel_location_request = orig_cancel
        assert r_u.status_code == 403, r_u.text
        bu = r_u.json()
        assert bu.get("ok") is False and bu.get("status") != "cancelled"
        assert bu.get("code") == "unverified_caller"

        # In-process `find_live_session` branch also never fakes ok on non-cancelled.
        class _FakeLiveSess:
            async def cancel_location_request(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
                return {"ok": True, "status": "ignored", "reason": "unverified_caller"}

        mp = pytest.MonkeyPatch()
        mp.setattr(
            "local_operator.session.session.find_live_session",
            lambda _sid: _FakeLiveSess(),
        )
        try:
            r_ip = await rig.phone_cancel(rig.open_prompt(), reason="declined")
        finally:
            mp.undo()
        assert r_ip.status_code == 403 and r_ip.json().get("ok") is False
        assert r_ip.json().get("status") != "cancelled"

        # 2. `daemon.request` raising TimeoutError / ConnectionError / RuntimeError.
        for exc, want_status in (
            (TimeoutError("boom"), 504),
            (ConnectionError("reset"), 503),
            (RuntimeError("boom"), 503),
        ):
            mp2 = pytest.MonkeyPatch()

            async def _raise(*_a: Any, _exc: Exception = exc, **_kw: Any) -> dict[str, Any]:
                raise _exc

            mp2.setattr(rig.dm, "request", _raise)
            try:
                rc = await rig.phone_cancel(rig.open_prompt(), reason="declined")
                rp = await rig.phone_provide(rig.open_prompt())
            finally:
                mp2.undo()
            assert rc.status_code == want_status, (type(exc).__name__, rc.text)
            assert rc.json().get("ok") is False and rc.json().get("status") != "cancelled"
            assert rp.status_code == want_status, (type(exc).__name__, rp.text)
            assert rp.json().get("ok") is False

        # 3. Unknown session -> 404 ok=False on both endpoints.
        assert rig.client is not None
        r404 = await rig.client.post(
            "/api/location-cancel",
            json={
                "session_id": f"no-such-session-{uuid.uuid4().hex[:8]}",
                "request_id": "lr_" + uuid.uuid4().hex[:16],
                "reason": "cancelled",
            },
            headers=rig.headers(rig.dev_a, rig.key_a),
        )
        assert r404.status_code == 404, r404.text
        assert r404.json().get("ok") is False
        assert r404.json().get("status") != "cancelled"

        # Unknown request_id on a live session -> non-200 truthful (ignored_stale or
        # refusal, NEVER fake cancelled when nothing was cancelled).
        req_open = rig.open_prompt()
        r_unknown_rid = await rig.phone_cancel(
            req_open, extra={"request_id": "lr_" + uuid.uuid4().hex[:16]}
        )
        assert r_unknown_rid.status_code != 200 or (
            r_unknown_rid.json().get("status") != "cancelled"
        ), r_unknown_rid.text
        assert req_open.settled is False

        ok_b, ok_s = _location_cancel_response_dict({"ok": True, "status": "cancelled"})
        assert ok_s == 200 and ok_b["ok"] is True and ok_b["status"] == "cancelled"
        st_b, st_s = _location_cancel_response_dict(
            {"ok": True, "status": "ignored_stale", "request_id": "r1"}
        )
        assert st_s == 200 and st_b["status"] == "ignored_stale"
        bad_b, bad_s = _location_cancel_response_dict(
            {"ok": True, "status": "ignored", "reason": "unverified_caller"}
        )
        assert bad_s == 403 and bad_b["ok"] is False and bad_b["status"] != "cancelled"


@pytest.mark.asyncio
async def test_paired_phone_signed_location_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.operator import devices
    from local_operator.operator.verify import key_id_for, location_signed_message
    from tests.unit.session.runtime.test_approval_authority_seam import (
        _install_operator_key,
        _issue_device_certificate,
        _new_device_key,
    )
    from tests.unit.session.runtime.test_location_authority_and_chain import _digest_for

    anchor = _install_operator_key(tmp_path)
    key, point = await _new_device_key()
    cert = _issue_device_certificate(tmp_path, point, label="test phone")
    async with _make_rig(tmp_path, monkeypatch, scenario="A", anchor=anchor) as rig:
        client = rig.client
        assert client is not None
        sid = rig.live.record.session_id
        url = f"/api/sessions/{sid}"
        headers = rig.headers(rig.dev_a, rig.key_a)
        req = rig.open_prompt()
        body = rig.provide_body(req)
        body.pop("session_id")

        async def signed_fix() -> dict[str, Any]:
            request_id = body["request_id"]
            challenge = await client.post(
                f"{url}/operator/challenge",
                headers=headers,
                json={"action": "location", "request_id": request_id},
            )
            assert challenge.status_code == 200
            message = location_signed_message(
                session_id=sid,
                request_id=request_id,
                challenge=challenge.json()["challenge"],
                location_digest=_digest_for(body),
            )
            return {
                "op": "location_provide",
                **body,
                "operator_key_id": anchor.key_id,
                "operator_cert": cert,
                "operator_sig": key.sign(message, ec.ECDSA(hashes.SHA256())).hex(),
            }

        # Neither a valid custody proof nor a valid device signature alone may
        # turn a tampered or foreign signed HTTP delivery into a successful fix.
        signed = await signed_fix()
        route = f"{url}/command"
        partial = {k: v for k, v in signed.items() if k != "operator_sig"}
        assert (await client.post(route, headers=headers, json=partial)).status_code == 422
        foreign = {**signed, "session_id": "other"}
        assert (await client.post(route, headers=headers, json=foreign)).status_code == 400
        assert (await client.post(route, json=signed)).status_code == 403
        bad = await client.post(route, headers=headers, json={**signed, "lat": 1.0})
        assert bad.status_code == 403, bad.text
        # The failed digest spent its challenge: the original cannot be replayed.
        assert (await client.post(route, headers=headers, json=signed)).status_code == 403
        assert not req.settled
        wrong = await client.post(
            route, headers=rig.headers(rig.dev_b, rig.key_b), json=await signed_fix()
        )
        assert wrong.status_code == 403 and wrong.json()["code"] == "target_mismatch"
        assert not req.settled
        good = await client.post(route, headers=headers, json=await signed_fix())
        assert good.status_code == 200, good.text
        assert good.json()["detail"] == "accepted" and good.json()["ok"] is True
        assert req.state == "completed"

        async def assert_closed(payload: dict[str, Any]) -> None:
            response = await client.post(route, headers=headers, json=payload)
            assert response.status_code == 409, response.text
            receipt = response.json()
            assert receipt["ok"] is False and receipt["code"] == "unknown_or_closed_request"
            assert receipt["status"] == receipt["detail"] == "ignored_stale"

        # A new signature authenticates the caller, not delivery to a still-open prompt.
        await assert_closed(await signed_fix())
        body["request_id"] = "lr_never_opened"
        await assert_closed(await signed_fix())
        late = rig.open_prompt()
        body = rig.provide_body(late)
        body.pop("session_id")
        signed_late = await signed_fix()
        assert (await rig.phone_cancel(late)).status_code == 200
        await assert_closed(signed_late)
        await assert_closed({"op": "location_provide", **body})
        assert late.state == "denied"

        devices.record_revocation(tmp_path, key_id_for(point))
        revoked = await client.post(route, headers=headers, json=signed)
        assert revoked.status_code == 403 and revoked.json()["code"] == "operator_device_revoked"


@pytest.mark.asyncio
async def test_forward_location_command_and_command_route_truthful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="A") as rig:
        hdrs = {"X-Lop-Device": rig.dev_a, "X-Lop-Device-Key": rig.key_a}
        req = rig.open_prompt()
        body = {"op": "location_provide", **rig.provide_body(req)}
        r1 = await _forward_location_command(
            daemon=rig.dm, entry=rig.entry, body=body, headers=hdrs
        )
        assert r1.status_code == 200, r1.body
        b1 = json.loads(bytes(r1.body).decode("utf-8"))
        assert b1.get("ok") is True and b1.get("status") == "accepted"
        assert req.state == "completed"

        req2 = rig.open_prompt()
        r2 = await _forward_location_command(
            daemon=rig.dm,
            entry=rig.entry,
            body={
                "op": "location_cancel",
                "session_id": str(rig.live.record.session_id),
                "request_id": req2.request_id,
                "reason": "declined",
            },
            headers=hdrs,
        )
        assert r2.status_code == 200, r2.body
        b2 = json.loads(bytes(r2.body).decode("utf-8"))
        assert b2.get("ok") is True and b2.get("status") == "cancelled"
        assert req2.settled is True and req2.state == "denied"

        mp = pytest.MonkeyPatch()

        async def _to(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise TimeoutError("timeout")

        mp.setattr(rig.dm, "request", _to)
        try:
            req3 = rig.open_prompt()
            r3 = await _forward_location_command(
                daemon=rig.dm,
                entry=rig.entry,
                body={
                    "op": "location_cancel",
                    "session_id": str(rig.live.record.session_id),
                    "request_id": req3.request_id,
                    "reason": "cancelled",
                },
                headers=hdrs,
            )
            assert r3.status_code == 504
            b3 = json.loads(bytes(r3.body).decode("utf-8"))
            assert b3.get("ok") is False and b3.get("status") != "cancelled"
        finally:
            mp.undo()

        r4 = await _forward_location_command(
            daemon=rig.dm,
            entry=None,
            body={
                "op": "location_cancel",
                "session_id": str(rig.live.record.session_id),
                "request_id": "lr_nonexistent",
                "reason": "cancelled",
            },
            headers=hdrs,
        )
        assert r4.status_code != 200
        assert json.loads(bytes(r4.body).decode("utf-8")).get("ok") is False

        # `/command` route handler for a valid phone cancel matches canonical handler.
        assert rig.client is not None
        req5 = rig.open_prompt()
        r5 = await rig.client.post(
            f"/api/sessions/{rig.live.record.session_id}/command",
            json={
                "op": "location_cancel",
                "request_id": req5.request_id,
                "reason": "declined",
            },
            headers=hdrs,
        )
        assert r5.status_code == 200, r5.text
        assert r5.json().get("status") == "cancelled"
        assert req5.settled is True


def _install_courier_counters(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"dial": 0, "proj": 0}
    orig_dial = daemon_mod._dial
    orig_fan_out = daemon_mod._fan_out

    async def _counting_dial(daemon_arg: Any, entry_arg: SessionEntry) -> None:
        counts["dial"] += 1
        await orig_dial(daemon_arg, entry_arg)

    def _counting_fan_out(entry: Any, daemon: Any = None, *, inline_ui_only: bool = False) -> Any:
        out = orig_fan_out(entry, daemon, inline_ui_only=inline_ui_only)
        if entry is rig.entry and not inline_ui_only:
            counts["proj"] += 1
        return out

    monkeypatch.setattr(daemon_mod, "_dial", _counting_dial)
    monkeypatch.setattr(daemon_mod, "_fan_out", _counting_fan_out)
    return counts


async def _force_processed_repaint(rig: _Rig, counts: dict[str, int]) -> None:
    """Push ordinary non-location projection frames and await daemon processing."""
    before = counts["proj"]
    pid = int(rig.live.record.pid)
    for _ in range(2):
        await rig.dm.request(pid, "snapshot")
    deadline = time.monotonic() + 3.0
    while counts["proj"] <= before and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert counts["proj"] > before, "projection repaint not processed by daemon reader"


@pytest.mark.asyncio
async def test_repaint_preserves_courier_nonce_and_zero_redial_provides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="A") as rig:
        pid = int(rig.live.record.pid)
        w0 = rig.entry.writer
        nonce0 = str(rig.entry.location_courier_nonce)
        assert w0 is not None and nonce0
        pair0 = rig.dm._location_courier_nonces.get(pid)
        assert pair0 is not None and pair0[0] is w0 and pair0[1] == nonce0

        counts = _install_courier_counters(rig, monkeypatch)
        await _force_processed_repaint(rig, counts)
        assert rig.entry.writer is w0
        assert rig.entry.location_courier_nonce == nonce0
        pair = rig.dm._location_courier_nonces.get(pid)
        assert pair is not None and pair[0] is w0 and pair[1] == nonce0

        for _ in range(5):
            await _force_processed_repaint(rig, counts)
            assert rig.entry.location_courier_nonce == nonce0
            req = rig.open_prompt()
            r = await rig.phone_provide(req)
            assert r.status_code == 200, r.text
            body = r.json()
            assert body.get("ok") is True and body.get("status") == "accepted", body
            assert req.settled is True and req.state == "completed"

        assert counts["dial"] == 0, f"expected 0 redials, saw {counts['dial']}"
        assert rig.entry.location_courier_nonce == nonce0
        pair = rig.dm._location_courier_nonces.get(pid)
        assert pair is not None and pair[0] is w0 and pair[1] == nonce0


@pytest.mark.asyncio
async def test_concurrent_burst_after_repaint_zero_dials_zero_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        pid = int(rig.live.record.pid)
        w0 = rig.entry.writer
        nonce0 = str(rig.entry.location_courier_nonce)
        assert w0 is not None and nonce0

        counts = _install_courier_counters(rig, monkeypatch)
        await _force_processed_repaint(rig, counts)
        assert rig.entry.location_courier_nonce == nonce0
        pair = rig.dm._location_courier_nonces.get(pid)
        assert pair is not None and pair[0] is w0 and pair[1] == nonce0

        req = rig.open_prompt()
        results = await asyncio.gather(
            *(rig.phone_cancel(req, reason="declined") for _ in range(4))
        )
        bodies = [r.json() for r in results]
        for r, b in zip(results, bodies):
            assert r.status_code == 200, (r.status_code, r.text)
            assert b.get("ok") is True, b
            assert b.get("status") in ("cancelled", "ignored_stale"), b
            assert "session_not_connected" not in r.text and "location_unavailable" not in r.text
        assert sum(1 for b in bodies if b.get("status") == "cancelled") == 1
        assert req.settled is True and req.state == "denied"

        await _force_processed_repaint(rig, counts)
        req2 = rig.open_prompt()
        r2 = await rig.phone_provide(req2)
        assert r2.status_code == 200 and r2.json().get("status") == "accepted", r2.text
        assert counts["dial"] == 0, f"expected 0 redials, saw {counts['dial']}"
        assert rig.entry.writer is w0 and rig.entry.location_courier_nonce == nonce0


@pytest.mark.asyncio
async def test_forced_nonce_loss_concurrent_single_flight_redial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="A") as rig:
        counts = _install_courier_counters(rig, monkeypatch)
        req = rig.open_prompt()
        rig.entry.location_courier_nonce = ""

        results = await asyncio.gather(
            *(rig.phone_cancel(req, reason="declined") for _ in range(4))
        )
        bodies = [r.json() for r in results]
        for r, b in zip(results, bodies):
            assert r.status_code == 200, (r.status_code, r.text)
            assert b.get("ok") is True, b
            assert b.get("status") in ("cancelled", "ignored_stale"), b
            assert "session_not_connected" not in r.text and "location_unavailable" not in r.text
        assert sum(1 for b in bodies if b.get("status") == "cancelled") == 1
        assert req.settled is True and req.state == "denied"
        assert counts["dial"] <= 1, f"expected <=1 redial, saw {counts['dial']}"

        await rig.wait_for_courier(timeout_s=3.0)
        req2 = rig.open_prompt()
        r2 = await rig.phone_provide(req2)
        assert r2.status_code == 200 and r2.json().get("status") == "accepted", r2.text
        assert counts["dial"] <= 1


@pytest.mark.asyncio
async def test_stale_reader_teardown_preserves_new_writer_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _make_rig(tmp_path, monkeypatch, scenario="B") as rig:
        pid = int(rig.live.record.pid)
        w_old = rig.entry.writer
        old_task = rig.dial_task
        assert w_old is not None and old_task is not None

        s_keep, s_new = socket.socketpair()
        _r_new, w_new = await asyncio.open_connection(sock=s_new)
        try:
            n_new = "nonce-for-new-writer-binding-0123456789"
            rig.entry.writer = w_new
            rig.entry.location_courier_nonce = n_new
            rig.dm._location_courier_nonces[pid] = (w_new, n_new)
            w_old.close()
            done, _pending = await asyncio.wait({old_task}, timeout=5.0)
            assert old_task in done, "old _dial reader did not exit on closed writer"

            assert rig.entry.writer is w_new
            assert rig.entry.location_courier_nonce == n_new
            pair = rig.dm._location_courier_nonces.get(pid)
            assert pair is not None and pair[0] is w_new and pair[1] == n_new
        finally:
            w_new.close()
            s_keep.close()
