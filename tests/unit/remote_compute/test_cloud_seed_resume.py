"""Only the authenticated original laptop copy can resume without a workspace."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import DocumentContent, Message
from local_operator.remote_compute import runner
from local_operator.remote_compute.session_seed import build_session_seed_archive
from local_operator.session.transcript import Transcript
from tests.unit.remote_compute.test_cloud_runner import (
    _bootstrap_fixture,
    _make_daemon_asgi,
    _supervisor_for_sse,
)

PRIOR = "aaaaaaaaaaaa"
NEW = "bbbbbbbbbbbb"
SNAPSHOT = "747e2530-b87a-4b34-9267-e739f10a87c3"
REPLACEMENT = "be0a9a28-a544-4cc4-b3ee-ce829fd8e01e"


def _bootstrap() -> dict[str, Any]:
    # Same vector as agent-server's authenticated TestCloudHTTPSeedBootstrap.
    # Its four fields are projected from the actual HTTP response; no relay data.
    path = Path(__file__).with_name("fixtures") / "session_only_bootstrap.json"
    return json.loads(path.read_bytes())


@pytest.mark.parametrize(
    "field,value",
    [
        ("active_generation", True),
        ("active_generation", 2),
        ("source_daemon_session_id", NEW),
        ("copy_trigger", "unknown"),
        ("session_only_snapshot_id", None),
        ("session_only_snapshot_id", [SNAPSHOT]),
        ("session_only_snapshot_id", REPLACEMENT),
        ("session_snapshot_id", REPLACEMENT),
        ("session_sha256", 1234),
        ("session_sha256", "z" * 64),
        ("workspace_snapshot_id", ""),
        ("workspace_sha256", "0" * 64),
        ("snapshot_id", SNAPSHOT),
        ("sha256", "a" * 64),
        ("file_manifest", []),
    ],
)
def test_marker_requires_exact_original_seed(field: str, value: Any) -> None:
    boot = _bootstrap()
    config, latest = boot["session_config"], boot["latest_snapshot"]
    seed = config["seed"]
    assert runner._is_session_only_seed(boot, config, latest)
    obj = boot if field in boot else seed if field in seed else latest
    obj[field] = value
    assert not runner._is_session_only_seed(boot, config, latest)


@pytest.mark.parametrize(
    "invalid", ["", "not-a-uuid", "0" * 32, str(uuid.UUID(int=0)), SNAPSHOT.upper()]
)
def test_matching_malformed_id_is_not_a_marker(invalid: str) -> None:
    boot = _bootstrap()
    config, latest = boot["session_config"], boot["latest_snapshot"]
    del latest["workspace_sha256"]
    assert not runner._is_session_only_seed(boot, config, latest)
    latest["workspace_sha256"] = None
    config["seed"]["session_only_snapshot_id"] = latest["session_snapshot_id"] = invalid
    assert not runner._is_session_only_seed(boot, config, latest)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["missing", "wrong", "unavailable", "timeout"])
async def test_no_second_start_when_original_resume_is_unconfirmed(outcome: str) -> None:
    calls = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if outcome == "timeout":
            raise httpx.ReadTimeout("offline", request=request)
        if outcome == "unavailable":
            return httpx.Response(404)
        body = {"ok": True, "session_id": NEW} if outcome == "wrong" else {"ok": True}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reply), base_url="http://127.0.0.1:4098"
    ) as client:
        with pytest.raises(runner.RunnerBootError):
            await runner.create_or_resume_daemon_session(
                client,
                bootstrap={**_bootstrap(), "cloud_session_id": "cloud-1"},
                mobile_password="fixture",
                restore_state="restored",
            )
    assert calls == ["/api/sessions/resume"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "original",
        "offline_copy",
        "unmarked",
        "replaced",
        "url_missing_id",
        "url_changed_id",
        "url_wrong_kind",
        "wrong_sha",
        "missing_workspace",
        "corrupt_workspace",
        "unreadable_transcript",
        "no_history",
        "invalid_message",
        "repo_expected",
        "marked_with_workspace",
    ],
)
async def test_seed_resume_uses_only_verified_passive_history(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    session = source / "sessions" / PRIOR
    history = Transcript(session)
    document = DocumentContent(
        filename="history.txt",
        mime_type="text/plain",
        data=base64.b64encode(b"synthetic history\n" * 100).decode(),
    )
    question_in = Message.user(
        "original question", documents=[document] if case == "offline_copy" else []
    )
    await history.append_message(question_in, producer_command_id="stale")
    await history.append_message(Message.assistant("original reply"))
    await history.append_custom("wake_schedules", {"schedules": [{"id": "old"}]})
    await history.append_custom("monitor_schedules", {"monitors": [{"id": "old"}]})
    history.flush()
    if case == "unreadable_transcript":
        (session / "transcript.jsonl").write_text("not a journal\n")
    elif case == "no_history":
        (session / "transcript.jsonl").write_text(history.entries()[-1].to_json() + "\n")
    elif case == "invalid_message":
        (session / "transcript.jsonl").write_text(
            '{"id":"row","type":"message","payload":{"role":"user","content":123}}\n'
        )
    (session / "asks.jsonl").write_text('{"kind":"answered"}\n')
    (session / "approvals.json").write_text('{"mode":"auto"}')
    built = build_session_seed_archive(source, PRIOR, tmp_path / "seed")
    boot = _bootstrap_fixture()
    boot.update(_bootstrap())
    boot["latest_snapshot"]["session_sha256"] = built.sha256
    latest, seed = boot["latest_snapshot"], boot["session_config"]["seed"]
    workspace_bytes = b"wrong workspace"
    if case == "offline_copy":
        seed["copy_trigger"] = "laptop_offline"
    elif case == "unmarked":
        del seed["session_only_snapshot_id"]
    elif case == "replaced":
        latest["session_snapshot_id"] = REPLACEMENT
    elif case == "wrong_sha":
        latest["session_sha256"] = "0" * 64
    elif case == "repo_expected":
        boot["session_config"]["repo_url"] = "https://example.invalid/repo"
    elif case in ("missing_workspace", "corrupt_workspace"):
        latest.update(workspace_snapshot_id=REPLACEMENT, workspace_sha256="0" * 64)
    elif case == "marked_with_workspace":
        workspace = tmp_path / "workspace-to-archive"
        workspace.mkdir()
        (workspace / "note").write_text("unexpected")
        paired = runner.build_workspace_archive(workspace, tmp_path / "paired")
        latest.update(workspace_snapshot_id=REPLACEMENT, workspace_sha256=paired.sha256)
        workspace_bytes = paired.path.read_bytes()

    def get(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.host == "storage.invalid"
        assert "authorization" not in request.headers and "cookie" not in request.headers
        if request.url.path == "/workspace":
            return httpx.Response(200, content=workspace_bytes)
        return httpx.Response(200, content=built.path.read_bytes())

    async def snapshot_url(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        kind = body["kind"]
        assert body == {"op": "get", "kind": kind, "snapshot_id": latest[kind + "_snapshot_id"]}
        if kind == "workspace" and case == "missing_workspace":
            return 404, {}
        url = "https://storage.invalid/" + kind
        response = {
            "snapshot_id": body["snapshot_id"],
            "kind": kind,
            "url": url,
            "download_url": url,
        }
        if case == "url_missing_id":
            del response["snapshot_id"]
        elif case == "url_changed_id":
            response["snapshot_id"] = REPLACEMENT
        elif case == "url_wrong_kind":
            response["kind"] = "workspace"
        return 200, response

    # Use different daemon IDs so a successful /start cannot masquerade as /resume.
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    app = _make_daemon_asgi(captured, sid=NEW)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:4098"
    ) as loopback:
        supervisor, control = _supervisor_for_sse(tmp_path, loopback)
        supervisor.state.active_generation = 1
        supervisor.state.daemon_session_id = ""
        client = httpx.Client
        monkeypatch.setattr(supervisor, "_snapshot_url", snapshot_url)
        monkeypatch.setattr(
            httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(get), **kw)
        )
        try:
            supervisor.validate_bootstrap(boot, 1)
            state = await supervisor._step4_restore_snapshots(boot)
            supervisor._apply_seed_indexes(boot)
            active = await supervisor._step8_start_session_and_drain(boot)
            assert control.posts[-1][1]["daemon_session_id"] == active
            assert not captured["commands"]
            if case not in ("original", "offline_copy"):
                assert state == "history_only" and active == NEW
                assert not captured["resume_bodies"] and len(captured["start_bodies"]) == 1
                return
            assert state == "restored" and active == PRIOR
            assert captured["resume_bodies"] == [{"session_id": PRIOR}]
            assert not captured["start_bodies"]
            folder = supervisor.config_dir / "sessions" / active
            restored = Transcript(folder, read_only=True)
            question, reply = restored.build_llm_history()
            assert isinstance(question, Message) and question.role == "user"
            assert isinstance(reply, Message) and reply.role == "assistant"
            assert question.content[0] == question_in.content[0]
            if case == "offline_copy":
                media = question.content[1]
                assert isinstance(media, DocumentContent) and media.data == document.data
            assert reply.content == Message.assistant("original reply").content
            assert all("producer_command_id" not in row.payload for row in restored.entries())
            assert not (folder / "asks.jsonl").exists() and not (folder / "approvals.json").exists()
            for kind in ("wake", "monitor"):
                assert restored.latest_custom(kind + "_schedules") is None
                assert not (supervisor.config_dir / (kind + "s") / f"{PRIOR}.json").exists()
        finally:
            await supervisor._cleanup()
            await supervisor._ensure_shared_client().aclose()
