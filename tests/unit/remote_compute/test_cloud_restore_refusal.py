"""Offline runner bootstrap through the real control client and private startup channel."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import tarfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.config import ConfigManager
from local_operator.harness.types import Message
from local_operator.remote_compute import runner
from local_operator.remote_compute.runner_requests import _Channel, receive_cutoff
from local_operator.remote_compute.session_seed import build_session_seed_archive
from local_operator.session.model_selection import read_model_selection
from local_operator.session.transcript import Transcript
from local_operator.session_factory import resolve_hosting_model
from tests.unit.remote_compute.test_cloud_runner import (  # noqa: F401 — step 5 env fixture
    _bootstrap_fixture,
    _isolated_daemon_env,
    _make_tar,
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
        ("paired_saved", 200),
        ("wrong_provider", 200),
        ("original_missing_provider", 200),
        ("original_missing_model", 200),
        ("blank_model", 200),
        ("bad_model", 200),
        ("token_model", 200),
        ("oversize_model", 200),
        ("control_model", 200),
        ("workspace_scratch", 200),
        ("workspace_link", 200),
        ("workspace_hardlink", 200),
        ("workspace_linked_scratch", 200),
        ("workspace_config", 200),
        ("workspace_token", 200),
        ("workspace_duplicate", 200),
        ("workspace_malformed", 200),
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
        ("paired_empty_cut", 200),
        ("original_empty_cut", 200),
        ("original_role_only", 200),
        ("paired_role_only", 200),
        ("original_whitespace", 200),
        ("paired_whitespace", 200),
        ("wrong_pid_ack", 200),
        ("failed_ack", 200),
        ("idle_failed_ack", 200),
        ("mismatched_channel_ack", 200),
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
    paired = case in {"paired", "paired_saved"}
    valid = paired or case in {"user_requested", "laptop_offline"}
    original = case in {"user_requested", "laptop_offline"} or case.startswith("original_")
    conflict = case in {"bootstrap_conflict", "conflict_no_binding"}
    archives: dict[str, runner.BuiltArchive] = {}
    latest: dict[str, Any] = {}
    if case not in {"fresh", "cursor_only"}:
        boot.update(_bootstrap())
        config = boot["session_config"]
        latest = boot["latest_snapshot"]
        if original:
            config["seed"]["copy_trigger"] = case if valid else "user_requested"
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
        elif case == "paired":
            del config["seed"]  # a Cloud-born session has no laptop metadata
        elif case == "user_requested":
            config["model_id"] = "auto"
        elif case == "wrong_provider":
            config["provider"] = "openai"
        elif case == "original_missing_provider":
            del config["provider"]
        elif case == "original_missing_model":
            del config["model_id"]
        elif case == "blank_model":
            config["model_id"] = "   "
        elif case == "bad_model":
            config["model_id"] = ["auto"]
        elif case == "token_model":
            config["model_id"] = "fixture"
        elif case == "oversize_model":
            config["model_id"] = "a" * 201
        elif case == "control_model":
            config["model_id"] = "bad\x00model"
        source = tmp_path / "source" / "sessions"
        folder = source / PRIOR
        history = Transcript(folder)
        selector = None
        if valid and case != "paired":
            # Only a paired checkpoint carries a live session selection. A laptop
            # copy must instead use bootstrap even when its journal chose otherwise.
            selector = "radient/auto" if case == "user_requested" else "openai/gpt-4o"
            await history.append_custom(
                "selected_model",
                {
                    "version": 2,
                    "selector": selector,
                    "effort": None,
                    "fast": False,
                    "boot": selector,
                },
            )
        if case.endswith(("role_only", "whitespace")):
            await history.append_message(
                Message.user("" if case.endswith("role_only") else "  \t ")
            )
        else:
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
        if selector:
            saved = read_model_selection(folder)
            assert saved is not None and saved.selector == selector
        if case.endswith("empty_cut"):
            file = folder / "transcript.jsonl"
            rows = [json.loads(row) for row in file.read_bytes().splitlines()]
            rows[2]["payload"] = {}
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if case == "shadow_journal":
            (folder / "transcript.jsonl.gz").write_bytes(b"different")
        if case == "corrupt_journal":
            with (folder / "transcript.jsonl").open("ab") as file:
                file.write(b"not-json\n")
        (folder / "asks.jsonl").write_text('{"kind":"answered"}\n')
        (folder / "approvals.json").write_text('{"mode":"auto"}')
        project = tmp_path / "project"
        project.mkdir()
        if paired:
            (project / "empty").write_bytes(b"")
            (project / "data").write_bytes(b"retained workspace")
        archives = {
            "workspace": runner.build_workspace_archive(project, tmp_path / "ws"),
            "session": (
                build_session_seed_archive(source.parent, PRIOR, tmp_path / "ss")
                if original and valid
                else runner.build_session_archive(source, PRIOR, tmp_path / "ss")
            ),
        }
        if case.startswith("workspace_"):
            path = archives["workspace"].path
            if case == "workspace_malformed":
                path.write_bytes(b"not a tar")
            else:
                name = {
                    "workspace_scratch": "tmp/./snapshots/bad",
                    "workspace_link": "alias/bad",
                    "workspace_config": "config/local-operator/bad",
                }.get(case, "bad")
                data = b"fixture" if case == "workspace_token" else b"not runtime state"
                rows = [(name, data, tarfile.REGTYPE)]
                if case == "workspace_duplicate":
                    rows.append(("./bad", b"duplicate", tarfile.REGTYPE))
                _make_tar(path, rows)
            archives["workspace"].sha256 = runner._sha256_file(path)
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
    command_id = "4cdcfed1-df9e-44c6-b187-62380a5b5bbf"
    command = {"seq": 1, "command_id": command_id, "text": "new prompt"}
    boot["queued_commands"] = [] if case == "idle_failed_ack" else [command, command]
    generation = boot["active_generation"]
    requests: list[str] = []
    syncs: list[dict[str, Any]] = []
    received: list[dict[str, Any]] = []
    daemon = SimpleNamespace(cloud_requests=None, cloud_team_target=None)
    children: list[socket.socket] = []
    starts: list[asyncio.Task[int]] = []
    exchanges: list[asyncio.Task[None]] = []
    workspace = tmp_path / "workspace"
    cfg = workspace / "config" / "local-operator"
    wake = cfg / "wakes" / f"{PRIOR}.json"
    if case == "workspace_link":
        workspace.mkdir()
        (workspace / "alias").symlink_to("tmp/snapshots", target_is_directory=True)
    elif case == "workspace_hardlink":
        cfg.mkdir(parents=True)
        (cfg / "private").write_bytes(b"unchanged")
        (workspace / "bad").hardlink_to(cfg / "private")
    elif case == "workspace_linked_scratch":
        (workspace / "tmp").mkdir(parents=True)
        (tmp_path / "external").mkdir()
        (workspace / "tmp" / "snapshots").symlink_to(
            tmp_path / "external", target_is_directory=True
        )
    if case == "laptop_offline":
        cfg.mkdir(parents=True)
        (cfg / "config.yml").write_text(
            "values:\n  hosting: openai\n  model_name: stale\n  tool_approval_mode: auto\n"
        )
    if paired:
        # In ECS the volume is writable but its parent is the read-only image.
        mkdir = os.mkdir

        def volume_mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
            if Path(path).parent == workspace.parent and Path(path) != workspace:
                raise OSError(errno.EROFS, "Read-only file system", path)
            mkdir(path, *args, **kwargs)

        monkeypatch.setattr(os, "mkdir", volume_mkdir)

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
                return httpx.Response(
                    200, json={"ok": True, "session_id": PRIOR, "pid": 42, "starting": True}
                )
            # Mirror the real early spawn answer without executing a child.
            loop = asyncio.get_running_loop()
            env = {"LOP_MOBILE_CHILD_RESUME": PRIOR}
            exited = loop.create_future()
            with daemon.cloud_requests.child(env, loop, exited) as (fd,):
                child = socket.socket(fileno=os.dup(fd))
                children.append(child)
            await asyncio.sleep(0)  # let the spawn callback attach its private socket
            child.setblocking(False)
            with pytest.raises(BlockingIOError):
                child.recv(1)

            async def activate() -> None:
                channel = _Channel(child)
                identity = {"pid": 43 if case == "mismatched_channel_ack" else 42}
                await channel.send({"constructed": PRIOR, **identity})
                if case != "mismatched_channel_ack":
                    assert await channel.read() == {"activate": PRIOR, **identity}
                    await channel.send({"active": PRIOR, **identity})
                    assert await channel.read() == {"confirmed": PRIOR, **identity}

            async def ready() -> int:
                assert await receive_cutoff(child) == 0
                assert not wake.exists() and "relay" not in requests and not syncs
                if case.endswith("failed_ack"):
                    raise RuntimeError("constructor failed")
                # Use the real child preflight before the owner may report
                # constructed, without launching a process or making a model call.
                cm = ConfigManager(config_dir=cfg, require_saved_approval=True)
                assert cm.get_config_value("tool_approval_mode") == "ask"
                args = Namespace(
                    hosting=None, model=None, resume=PRIOR, model_selection_override=False
                )
                expected_model = (
                    ("openai", "gpt-4o")
                    if case == "paired_saved"
                    else ("radient", boot["session_config"]["model_id"])
                )
                assert resolve_hosting_model(None, args, cm) == expected_model
                exchanges.append(asyncio.create_task(activate()))
                return 42

            if valid or case.endswith("failed_ack") or case == "mismatched_channel_ack":
                starts.append(asyncio.create_task(ready()))
                daemon.cloud_requests.bind_start(PRIOR, 42, exited, starts[-1])
            elif case == "wrong_pid_ack":
                daemon.cloud_requests.bind_start(PRIOR, 43, exited, asyncio.current_task())
            if case == "lost_ack":
                raise httpx.ReadTimeout("offline")
            if case == "duplicate_ack":
                raw = f'{{"ok":true,"session_id":"{NEW}","session_id":"{PRIOR}"}}'
                return httpx.Response(200, content=raw)
            response: dict[str, Any] = {"ok": True, "starting": True, "pid": 42}
            if case != "missing_ack":
                response["session_id"] = NEW if case == "wrong_ack" else PRIOR
            return httpx.Response(200, json=response)
        assert json.loads(req.content) == {
            "op": "prompt",
            "command_id": command_id,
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
            workspace_root=workspace,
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
    await asyncio.gather(*exchanges)
    for child in children:
        with child:
            assert child.recv(1) == b""  # no unread startup frame even on lost HTTP response
    if case.startswith("workspace_"):
        assert not any((workspace / "tmp" / "snapshots").iterdir())
        assert not (cfg / "bad").exists()
        if case == "workspace_token":
            assert not (workspace / "bad").exists()
        elif case == "workspace_hardlink":
            assert (cfg / "private").read_bytes() == b"unchanged"
    assert "fixture" not in (cfg / "config.yml").read_text()
    assert not (cfg / "sessions" / PRIOR / "asks.jsonl").exists()
    assert not (cfg / "sessions" / PRIOR / "approvals.json").exists()
    actions = [s for s in requests if s.startswith("/") or s == "relay"]
    if case == "fresh" or valid:
        assert code == 0
        sid = NEW if case == "fresh" else PRIOR
        expected = (
            ["/api/sessions/resume", "relay"] if sid == PRIOR else ["relay", "/api/sessions/start"]
        )
        assert actions == [*expected, f"/api/sessions/{sid}/command"]
        assert syncs[-1]["status"] == "ready" and syncs[-1]["daemon_session_id"] == sid
        assert syncs[-1]["delivered_command_ids"] == [command_id]
        assert wake.exists() == paired
        if paired:
            assert (workspace / "empty").read_bytes() == b""
            assert (workspace / "data").read_bytes() == b"retained workspace"
            assert not any((workspace / "tmp" / "snapshots").iterdir())
        if sid == PRIOR:
            history = Transcript(cfg / "sessions" / PRIOR, read_only=True)
            assert bool(history.latest_custom("wake_schedules")) == paired
            assert bool(read_model_selection(history.directory)) == (case == "paired_saved")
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
@pytest.mark.parametrize("seed", [False, True])
@pytest.mark.parametrize("kind", ["summary", "archive", "retained", "empty"])
async def test_only_effective_compaction_context_survives(
    tmp_path: Path, seed: bool, kind: str
) -> None:
    source = tmp_path / "source"
    history = Transcript(source / PRIOR)
    await history.append_message(Message.user("excluded"))
    reply = Message.assistant("retained")
    await history.append_message(reply)
    await history.append_compaction("summary", reply.id, 123)
    history.flush()
    # A real archive and the actual replay cut, including a *later* marker
    # which can erase an earlier, valid window. An envelope alone is not text.
    payload: dict[str, Any] = {
        "summary": "summary" if kind == "summary" else "  ",
        "first_kept_entry_id": reply.id if kind == "retained" else None,
    }
    if kind == "archive":
        payload["preserve_data"] = {"snapcompact": {"text_head": "retained edge"}}
    with (source / PRIOR / "transcript.jsonl").open("a") as out:
        out.write(json.dumps({"id": "last", "type": "compaction", "payload": payload}) + "\n")
    archive = runner.build_session_archive(source, PRIOR, tmp_path / "archive")
    cfg = tmp_path / "cfg"
    assert runner.restore_session_transcript_archive(
        archive.path, cfg, PRIOR, run_token="", session_only_seed=seed, require_replayable=True
    ) == (kind != "empty")
    if kind == "empty":
        assert not (cfg / "sessions" / PRIOR).exists()
    else:
        rows = Transcript(cfg / "sessions" / PRIOR, read_only=True).build_llm_history()
        assert [m.text for m in rows if isinstance(m, Message)] == (
            ["retained"] if kind == "retained" else []
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [False, True])
@pytest.mark.parametrize("kind", ["media", "stored", "tool", "text"])
async def test_uncut_content_streams_without_materializing_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: bool, kind: str
) -> None:
    from local_operator.harness.types import ImageContent, ToolCall
    from local_operator.session.attachments import AttachmentStore
    from tests.unit.session.test_attachments import PNG_B64

    source = tmp_path / "source"
    journal = Transcript(source / PRIOR)
    journal._attachments = AttachmentStore(source / PRIOR / "attachments")
    await journal.append_message(Message.user(" "))
    message = {
        "media": Message.user(
            "",
            images=[
                ImageContent(
                    data="R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==", mime_type="image/gif"
                )
            ],
        ),
        "stored": Message.user("", images=[ImageContent(data=PNG_B64)]),
        "tool": Message.assistant(tool_calls=[ToolCall(name="read", arguments={"path": "a"})]),
        "text": Message.user("kept"),
    }[kind]
    await journal.append_message(message)
    journal.flush()
    archive = runner.build_session_archive(source, PRIOR, tmp_path / "archive")
    monkeypatch.setattr(runner, "_has_replay_context", lambda *_: pytest.fail("uncut full replay"))
    cfg = tmp_path / "cfg"
    assert runner.restore_session_transcript_archive(
        archive.path, cfg, PRIOR, run_token="", session_only_seed=seed, require_replayable=True
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    replay = Transcript(cfg / "sessions" / PRIOR, read_only=True).build_llm_history()
    if kind == "stored":
        assert list((cfg / "attachments").glob("*.bin"))
    assert replay[-1].model_dump() == message.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [False, True])
async def test_prune_cannot_leave_only_empty_blocks(tmp_path: Path, seed: bool) -> None:
    from local_operator.harness.types import ImageContent, ToolCall

    source = tmp_path / "source"
    journal = Transcript(source / PRIOR)
    row = Message.user("prior")
    await journal.append_message(row)
    await journal.append_prune(row.id, " ")
    await journal.append_message(Message.user("", images=[ImageContent(mime_type="image/gif")]))
    await journal.append_message(Message.assistant(tool_calls=[ToolCall(name=" ")]))
    journal.flush()
    archive = runner.build_session_archive(source, PRIOR, tmp_path / "archive")
    assert not runner.restore_session_transcript_archive(
        archive.path,
        tmp_path / "cfg",
        PRIOR,
        run_token="",
        session_only_seed=seed,
        require_replayable=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "bad_wakes",
        "bad_monitors",
        "invalid_row",
        "load",
        "init",
        "cancel",
        "reply",
        "lost_confirmation",
        "wrong_confirmation",
        "success",
    ],
)
async def test_cloud_schedule_activation_is_all_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from local_operator.monitors import store as monitor_store
    from local_operator.remote_compute.runner_requests import serve_owner
    from local_operator.session.session import Session, _defer_schedules_for
    from local_operator.wakes import store as wake_store
    from tests.unit.monitors.test_session_index import _spec
    from tests.unit.session.test_session import MODEL

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    journal = Transcript(tmp_path / "sessions" / PRIOR)
    rows = [{"id": "w1", "message": "next", "next_due_at": 4102444800000}]
    monitors = [_spec().model_dump()]
    if failure == "invalid_row":
        monitors.append({"id": "m2"})
    await journal.append_custom(
        "wake_schedules", {"schedules": 123 if failure == "bad_wakes" else rows}
    )
    await journal.append_custom(
        "monitor_schedules", {"monitors": 123 if failure == "bad_monitors" else monitors}
    )
    journal.flush()
    wake = wake_store.entry_path(tmp_path, PRIOR)
    monitor = monitor_store.entry_path(tmp_path, PRIOR)
    # Failed activation must neither create a wake index nor erase or replace
    # an existing monitor entry it never owned. Check before Session.dispose.
    monitor.parent.mkdir(parents=True, exist_ok=True)
    prior = b'{"stopped_at": 123, "monitors": []}'
    monitor.write_bytes(prior)
    token = _defer_schedules_for.set(PRIOR)
    try:
        session = Session(
            model=MODEL,
            transcript=journal,
            session_id=PRIOR,
            tools=[],
            stream_fn=lambda *_: pytest.fail("unexpected turn"),
            system_blocks_provider=lambda: ["offline"],
        )
    finally:
        _defer_schedules_for.reset(token)
    parent, child = socket.socketpair()
    channel = _Channel(parent)
    live = SimpleNamespace(
        handle=SimpleNamespace(_session=session), _live=lambda: True, disconnect=lambda: None
    )
    if failure == "load":

        def fail_load() -> None:
            assert session._wake._timer is not None
            raise RuntimeError("second load")

        monkeypatch.setattr(session, "_load_monitor_schedules", fail_load)
    initialized = session.async_init

    async def init() -> None:
        await initialized()
        assert session._wake._timer is not None and session._monitors._timer is not None
        assert not wake.exists() and monitor.read_bytes() == prior
        # Force both due without sleeping or launching a tool or turn.
        assert await session._wake.pump(4102444800001) == 0
        assert await session._monitors.pump(4102444800001) == 0
        if failure == "init":
            raise RuntimeError("late activation failure")
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "reply":
            parent.close()

    monkeypatch.setattr(session, "async_init", init)
    task = asyncio.create_task(serve_owner(child, live))
    try:
        async with asyncio.timeout(15):
            assert await channel.read() == {"constructed": PRIOR, "pid": os.getpid()}
            await channel.send({"activate": PRIOR, "pid": os.getpid()})
            if failure in {"success", "lost_confirmation", "wrong_confirmation"}:
                assert await channel.read() == {"active": PRIOR, "pid": os.getpid()}
                # Even a delivered active frame is not a supervisor decision.
                assert session._schedules_deferred and not wake.exists()
                assert monitor.read_bytes() == prior
                if failure == "lost_confirmation":
                    parent.close()
                else:
                    pid = os.getpid() + int(failure == "wrong_confirmation")
                    await channel.send({"confirmed": PRIOR, "pid": pid})
            if failure == "success":
                # EOF after the decision lets the child finish before inspection.
                parent.close()
                await task
                assert not session._schedules_deferred
                assert json.loads(wake.read_bytes())["schedules"][0]["id"] == "w1"
                assert json.loads(monitor.read_bytes())["monitors"][0]["id"] == "m1"
            else:
                if failure in {"reply", "lost_confirmation", "wrong_confirmation"}:
                    await task  # a refused or closed peer ends the serving loop
                elif failure == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    with pytest.raises(RuntimeError if failure in {"load", "init"} else ValueError):
                        await task
                assert session._schedules_deferred
                assert session._wake._timer is None and session._monitors._timer is None
                assert not wake.exists() and monitor.read_bytes() == prior
    finally:
        parent.close()
        await asyncio.gather(task, return_exceptions=True)
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("restore,abort", [(True, False), (False, False), (True, True)])
async def test_daemon_ready_keeps_the_actual_ask_owner_until_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore: bool, abort: bool
) -> None:
    """The daemon's actual ready race must not cancel the private socket reaper."""
    from local_operator import procname
    from local_operator.mobile import attach_client
    from local_operator.mobile import daemon as mobile
    from local_operator.remote_compute.runner_requests import RunnerRequests
    from local_operator.session.runtime import launch
    from local_operator.session.runtime.cloud_requests import attach_owner
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.session import Session, _defer_schedules_for
    from tests.unit.remote_compute.test_live_cloud_requests import (
        BASE,
        HOST,
        SID,
        enqueue,
    )
    from tests.unit.session.test_session import MODEL

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(launch, "_prime_login_path", lambda: None)
    monkeypatch.setattr(procname, "spawn_identity", lambda *a, **k: ("fixture", "fixture"))
    pid = os.getpid()
    daemon, app = runner.build_mobile_daemon("fixture")
    daemon.cloud_requests = requests = RunnerRequests(
        session_id=SID,
        generation=3,
        tunnel_version=4,
        segment=None,
        gateway_cutoff=lambda: 0,
        hosts=frozenset({HOST}),
        target=lambda: PRIOR,
        control=object(),
        pending_restore=PRIOR if restore else None,
    )
    table = daemon.table.entries
    record = SimpleNamespace(pid=pid, session_id=PRIOR, heartbeat_at=1)
    loop = asyncio.get_running_loop()
    exited = loop.create_future()
    child_fd = loop.create_future()
    prepared = asyncio.Event()
    release = asyncio.Event()
    spawned = asyncio.Event()

    def spawn(_loop, watch, _argv, *, env, **kw):
        with requests.child(env, loop, watch) as (fd,):
            loop.call_soon_threadsafe(child_fd.set_result, socket.socket(fileno=os.dup(fd)))
        loop.call_soon_threadsafe(exited.set_result, watch)
        return SimpleNamespace(pid=pid, poll=lambda: None)

    async def prepare(rec):
        prepared.set()
        await release.wait()
        table[pid] = SimpleNamespace(record=rec, ended=False)

    def forbidden(*args, **kwargs):
        pytest.fail("A Cloud dispatch must never invoke generic continuation or run a model")

    monkeypatch.setattr(mobile, "_spawn_watched_runtime", spawn)
    monkeypatch.setattr(
        attach_client, "find_runtime_record", lambda *_: (record if exited.done() else None, None)
    )
    monkeypatch.setattr(daemon, "_prepare_phone_record", prepare)
    monkeypatch.setattr(attach_client, "continue_command", forbidden)
    folder = tmp_path / "sessions" / PRIOR
    journal = Transcript(folder)
    await journal.append_message(Message.user("earlier"))
    if restore:
        await journal.append_custom(
            "wake_schedules",
            {"schedules": [{"id": "later", "next_due_at": 4102444800000, "message": "next"}]},
        )
    journal.flush()
    wake = tmp_path / "wakes" / f"{PRIOR}.json"
    token = _defer_schedules_for.set(PRIOR if restore else None)
    try:
        session = Session(
            model=MODEL,
            transcript=journal,
            session_id=PRIOR,
            stream_fn=forbidden,
            tools=[],
            system_blocks_provider=lambda: ["offline"],
        )
    finally:
        _defer_schedules_for.reset(token)
    initialized = asyncio.Event()
    resume_init = asyncio.Event()
    if abort:
        original_init = session.async_init

        async def held_init() -> None:
            await original_init()
            initialized.set()
            await resume_init.wait()

        monkeypatch.setattr(session, "async_init", held_init)
    handle = ServingSessionHandle(
        session, loop, cwd=str(tmp_path), config_dir=tmp_path, cloud_owner=True
    )
    headers = {"Origin": f"https://{HOST}", "Cookie": runner.loopback_cookie_header("fixture")}
    try:
        async with (
            asyncio.timeout(15),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=f"https://{HOST}", headers=headers
            ) as client,
        ):
            start = asyncio.create_task(
                daemon.spawn_session(
                    str(tmp_path), resume=PRIOR, on_spawned=lambda _: spawned.set()
                )
            )
            await spawned.wait()
            child = await child_fd
            confirm = asyncio.create_task(requests.confirm_restore(PRIOR, pid)) if restore else None
            cutoff = await receive_cutoff(child)
            attach_owner(handle, child, SID, 3, segment_cutoff_ns=cutoff)
            await prepared.wait()
            assert not wake.exists() and not requests.owns(PRIOR, pid)
            assert not confirm or not confirm.done()
            payload = {
                "op": "prompt",
                "command_id": "4cdcfed1-df9e-44c6-b187-62380a5b5bbf",
                "text": "offline",
                "delivery": "queue",
            }
            path = f"/api/sessions/{PRIOR}/command"
            assert (await client.post(path, json=payload)).status_code == 409
            release.set()
            assert await start == pid
            if abort:
                assert confirm is not None
                await initialized.wait()
                # Cancel the supervisor, not the child: the latter completes
                # successfully while refusal work could still be yielding.
                candidate = requests._channels[PRIOR]
                confirm.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await confirm
                assert candidate.sock.fileno() == -1 and PRIOR not in requests._channels
                resume_init.set()
                assert handle._cloud_request_task is not None
                await handle._cloud_request_task
                assert not requests.owns(PRIOR, pid) and session._schedules_deferred
                assert session._wake._timer is None and not wake.exists()
                assert await session._wake.pump(4102444800001) == 0
                assert (await client.post(path, json=payload)).status_code == 409
                return
            if confirm:
                await confirm
            assert requests.owns(PRIOR, pid)
            ask = enqueue(handle)
            response = await client.get(BASE)
            # On the same socket, this response follows receipt of the decision.
            assert wake.exists() == restore
            assert (
                response.status_code == 200 and response.json()["items"][0]["ask"]["ask_id"] == ask
            )
            watch = await exited
            assert not watch.done()
            watch.set_result(0)
            await asyncio.sleep(0)  # run the reaper callback, not a readiness delay
            assert not requests.owns(PRIOR, pid)
            assert (await client.get(BASE)).status_code == 409
            assert (await client.post(path, json=payload)).status_code == 409
    finally:
        resume_init.set()
        release.set()
        if exited.done() and not exited.cancelled() and not exited.result().done():
            exited.result().set_result(0)
        requests.close()
        await daemon.close_phone_views()
        await handle.dispose()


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
