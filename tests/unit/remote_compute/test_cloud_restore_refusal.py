"""Offline runner bootstrap through the real control client and private startup channel."""

from __future__ import annotations

import asyncio
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.harness.types import Message
from local_operator.remote_compute import runner
from local_operator.remote_compute.runner_requests import receive_cutoff
from local_operator.session.transcript import Transcript
from tests.unit.remote_compute.test_cloud_runner import (  # noqa: F401 — step 5 env fixture
    _bootstrap_fixture,
    _isolated_daemon_env,
    _mock_shared,
)
from tests.unit.remote_compute.test_cloud_seed_resume import (
    NEW,
    PRIOR,
    REPLACEMENT,
    _bootstrap,
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_isolated_daemon_env")
@pytest.mark.parametrize(
    "case,report",
    [
        ("fresh", 200),
        ("paired", 200),
        ("user_requested", 200),
        ("laptop_offline", 200),
        ("bootstrap_conflict", 200),
        ("conflict_no_binding", 200),
        ("shadow_journal", 200),
        ("duplicate_ack", 200),
        ("no_child_ack", 200),
        ("unmarked", 200),
        ("missing_prior", 401),
        ("wrong_prior", 409),
        ("malformed_prior", 503),
        ("cursor_only", 200),
        ("no_workspace", 200),
        ("bad_workspace_hash", 200),
        ("wrong_workspace_id", 200),
        ("wrong_session_id", 200),
        ("missing_session_id", 200),
        ("mixed_refused", 200),
        ("corrupt_journal", 200),
        ("broken_cut", 200),
        ("bad_marker", 200),
        ("stale_task", 200),
        ("wrong_ack", 200),
        ("missing_ack", 200),
        ("lost_ack", "lost_request"),
        ("lost_ack", "lost_response"),
    ],
)
async def test_restore_boot_fences_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, report: int | str
) -> None:
    # Use a real paired checkpoint with live rows: resume failure must gate
    # BOTH the runner's indexes and the owner's independent journal replay.
    boot = _bootstrap_fixture()
    original = case in {"user_requested", "laptop_offline"}
    conflict = case in {"bootstrap_conflict", "conflict_no_binding"}
    archives: dict[str, runner.BuiltArchive] = {}
    latest: dict[str, Any] = {}
    if case not in {"fresh", "cursor_only"}:
        boot.update(_bootstrap())
        config = boot["session_config"]
        latest = boot["latest_snapshot"]
        if original:
            config["seed"]["copy_trigger"] = case
        else:
            boot["active_generation"] = 2
            del config["seed"]["session_only_snapshot_id"]
        if case == "bad_marker":
            config["seed"]["session_only_snapshot_id"] = None
        elif case == "missing_prior":
            del config["prior_daemon_session_id"]
            del config["seed"]
        elif case == "wrong_prior":
            config["prior_daemon_session_id"] = NEW
        elif case == "malformed_prior":
            config["prior_daemon_session_id"] = False
        source = tmp_path / "source"
        folder = source / PRIOR
        history = Transcript(folder)
        await history.append_message(Message.user("retained"), producer_command_id="old")
        reply = Message.assistant("prior reply")
        await history.append_message(reply)
        await history.append_compaction(
            "summary", "unknown" if case == "broken_cut" else reply.id, 100
        )
        await history.append_custom(
            "wake_schedules",
            {"schedules": [{"id": "future", "message": "next", "next_due_at": 4102444800000}]},
        )
        history.flush()
        if case == "shadow_journal":
            (folder / "transcript.jsonl.gz").write_bytes(b"different")
        if case == "corrupt_journal":
            with (folder / "transcript.jsonl").open("ab") as file:
                file.write(b"not-json\n")
        (folder / "asks.jsonl").write_text('{"kind":"answered"}\n')
        (folder / "approvals.json").write_text('{"mode":"auto"}')
        empty = tmp_path / "project"
        empty.mkdir()
        archives = {
            "workspace": runner.build_workspace_archive(empty, tmp_path / "ws"),
            "session": runner.build_session_archive(source, PRIOR, tmp_path / "ss"),
        }
        latest["session_sha256"] = archives["session"].sha256
        if not original and case != "unmarked":
            latest.update(
                workspace_snapshot_id=REPLACEMENT,
                workspace_sha256=(
                    "0" * 64 if case == "bad_workspace_hash" else archives["workspace"].sha256
                ),
            )
    elif case == "cursor_only":
        boot["last_mirror_cursor"] = 5
    command = {"seq": 1, "command_id": "current", "text": "new prompt"}
    boot["queued_commands"] = [command, command]
    generation = boot["active_generation"]
    requests: list[str] = []
    syncs: list[dict[str, Any]] = []
    received: list[dict[str, Any]] = []
    daemon = SimpleNamespace(cloud_requests=None, cloud_team_target=None)
    children: list[socket.socket] = []
    cfg = tmp_path / "cfg"
    wake = cfg / "wakes" / f"{PRIOR}.json"

    def storage(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "storage.invalid" and req.method == "GET"
        return httpx.Response(200, content=archives[req.url.path[1:]].path.read_bytes())

    def api(req: httpx.Request) -> httpx.Response:
        endpoint = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content)
        requests.append(endpoint)
        if endpoint == "bootstrap":
            if conflict:
                return httpx.Response(
                    409,
                    json={
                        "code": "snapshot_incomplete",
                        "msg": "private",
                        "cloud_session_id": "wrong",
                    },
                )
            return httpx.Response(200, json={"result": boot})
        if endpoint == "snapshot-url":
            kind = body["kind"]
            if (kind == "workspace" and case == "no_workspace") or (
                kind == "session" and case == "mixed_refused"
            ):
                return httpx.Response(404)
            data = {**body, "url": "https://storage.invalid/" + kind}
            if case == f"wrong_{kind}_id":
                data["snapshot_id"] = latest[
                    "session_snapshot_id" if kind == "workspace" else "workspace_snapshot_id"
                ]
            if case == "missing_session_id" and kind == "session":
                del data["snapshot_id"]
            return httpx.Response(200, json=data)
        if endpoint == "credentials":
            return httpx.Response(404)
        assert endpoint == "sync"
        syncs.append(body)
        if body.get("status") == "ready":
            supervisor.state.drain_event.set()
        if report == "lost_request":
            raise httpx.ConnectError("offline")
        received.append(body)
        if report == "lost_response":
            raise httpx.ReadTimeout("offline")
        # Legacy responses may assert settlement without supporting evidence.
        return httpx.Response(
            int(report),
            json={"ok": True, "accepted": True, "settled": case != "bootstrap_conflict"},
        )

    async def loopback(req: httpx.Request) -> httpx.Response:
        requests.append(req.url.path)
        if req.url.path == "/api/sessions/start":
            return httpx.Response(200, json={"ok": True, "session_id": NEW})
        if req.url.path == "/api/sessions/resume":
            assert json.loads(req.content) == {"session_id": PRIOR}
            assert daemon.cloud_team_target is None and not wake.exists()
            if case == "no_child_ack":
                return httpx.Response(200, json={"ok": True, "session_id": PRIOR})
            # Mirror the real early spawn answer without executing a child.
            loop = asyncio.get_running_loop()
            env = {"LOP_MOBILE_CHILD_RESUME": PRIOR}
            with daemon.cloud_requests.child(env, loop, loop.create_future()) as (fd,):
                child = socket.socket(fileno=os.dup(fd))
                children.append(child)
            await asyncio.sleep(0)  # let the spawn callback attach its private socket
            child.setblocking(False)
            with pytest.raises(BlockingIOError):
                child.recv(1)
            if case == "lost_ack":
                raise httpx.ReadTimeout("offline")
            if case == "duplicate_ack":
                raw = f'{{"ok":true,"session_id":"{NEW}","session_id":"{PRIOR}"}}'
                return httpx.Response(200, content=raw)
            response: dict[str, Any] = {"ok": True, "starting": True}
            if case != "missing_ack":
                response["session_id"] = NEW if case == "wrong_ack" else PRIOR
            return httpx.Response(200, json=response)
        assert json.loads(req.content) == {
            "op": "prompt",
            "command_id": "current",
            "text": "new prompt",
            "delivery": "queue",
        }
        return httpx.Response(200, json={"ok": True})

    async def relay(_: Any) -> None:
        requests.append("relay")

    async def done() -> int:
        return 0  # no runtime loops or snapshot uploads after the ready assertion

    monkeypatch.setattr(runner, "apply_prctl_hardening", lambda: None)
    http = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: http(transport=httpx.MockTransport(storage), **kw)
    )
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(api)) as client,
        httpx.AsyncClient(
            transport=httpx.MockTransport(loopback), base_url="http://127.0.0.1:4098"
        ) as local,
        _mock_shared() as shared,
    ):
        control = runner.RunnerControlClient(
            cloud_server_base_url=runner.DEFAULT_CLOUD_SERVER_BASE_URL,
            run_token="fixture",
            client=client,
        )
        supervisor = runner.CloudRunnerSupervisor(
            env={
                runner.ENV_GENERATION: str(generation + int(case == "stale_task")),
                runner.ENV_SESSION_ID: (
                    "" if case == "conflict_no_binding" else boot["cloud_session_id"]
                ),
            },
            workspace_root=tmp_path / "workspace",
            config_dir=cfg,
            control=control,
            shared_client=shared,
            loopback_client=local,
            daemon_factory=lambda _: (daemon, None),
            probe_fn=lambda **kw: {},
            start_servers=False,
        )
        monkeypatch.setattr(supervisor, "_step7_start_relay", relay)
        monkeypatch.setattr(supervisor, "_perform_drain", done)
        code = await asyncio.wait_for(supervisor.run(token="fixture", install_signals=False), 10)
    for child in children:
        with child:
            if case == "paired" or original:
                assert await receive_cutoff(child) == 0
            else:
                assert child.recv(1) == b""  # no startup frame even on lost HTTP response
    assert not (cfg / "sessions" / PRIOR / "asks.jsonl").exists()
    assert not (cfg / "sessions" / PRIOR / "approvals.json").exists()
    actions = [s for s in requests if s.startswith("/") or s == "relay"]
    if case in {"fresh", "paired"} or original:
        assert code == 0
        sid = NEW if case == "fresh" else PRIOR
        expected = (
            ["/api/sessions/resume", "relay"] if sid == PRIOR else ["relay", "/api/sessions/start"]
        )
        assert actions == [*expected, f"/api/sessions/{sid}/command"]
        assert syncs[-1]["status"] == "ready" and syncs[-1]["daemon_session_id"] == sid
        assert syncs[-1]["delivered_command_ids"] == ["current"]
        assert wake.exists() == (case == "paired")
        if sid == PRIOR:
            history = Transcript(cfg / "sessions" / PRIOR, read_only=True)
            assert bool(history.latest_custom("wake_schedules")) == (case == "paired")
            assert [m.text for m in history.build_llm_history() if isinstance(m, Message)] == [
                "prior reply"
            ]
        return
    assert code == 1 and not wake.exists()
    assert daemon.cloud_team_target is None and not supervisor.state.delivered_all
    if case in {"stale_task", "conflict_no_binding"}:
        assert requests == ["bootstrap"]
        return
    assert supervisor.state.terminal and supervisor.state.supervisor_stopping
    assert actions == (["/api/sessions/resume"] if case.endswith("_ack") else [])
    assert len(children) == (0 if case == "no_child_ack" else len(actions))
    assert syncs == [
        {
            "status": "error",
            "cloud_session_id": boot["cloud_session_id"],
            "active_generation": generation,
            "error_code": "runner_error",
        }
    ]
    assert received == ([] if report == "lost_request" else syncs)
    assert set(requests) <= {
        "bootstrap",
        "snapshot-url",
        "credentials",
        "sync",
        "/api/sessions/resume",
    }


@pytest.mark.asyncio
async def test_refused_owner_exits_before_constructing_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the child entry point, not a subprocess or a live scheduler."""
    from local_operator import gc_policy, gil_tuning, session_factory
    from local_operator.session.runtime import process, serving

    async def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A refused restore constructed a session")

    monkeypatch.setattr(serving, "spawn_owned_session", forbidden)
    monkeypatch.setattr(process, "_install_sighup_ignore", lambda *_: None)
    monkeypatch.setattr(process, "_watch_loaded_install", lambda: None)
    monkeypatch.setattr(process, "_install_watch", None)
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda **kw: None)
    monkeypatch.setattr(gil_tuning, "tune_interactive_switch_interval", lambda: None)
    monkeypatch.setattr(session_factory, "session_imports_warmed", lambda: True)
    monkeypatch.setenv("LOP_MOBILE_CHILD_RESUME", PRIOR)
    monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "0")
    parent, child = socket.socketpair()
    parent.close()
    monkeypatch.setenv("LOP_CLOUD_REQUEST_FD", str(child.detach()))
    assert await process.amain() == 2
