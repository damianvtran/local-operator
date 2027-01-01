"""Only the authenticated original laptop copy can resume without a workspace."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.compaction.cutpoint import elision_counts_of, injection_payload
from local_operator.harness.types import (
    CustomMessage,
    DocumentContent,
    Message,
    ModelSpec,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.remote_compute import runner
from local_operator.remote_compute.session_seed import build_session_seed_archive
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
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
@pytest.mark.parametrize(
    "case", ["wake", "skill", "aside", "rendered", "empty", "forward", "missing", "duplicate"]
)
async def test_compacted_seed_keeps_the_cut_and_user_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Replay through the real Session constructor, not just the on-disk rows."""
    source = tmp_path / "laptop"
    journal = Transcript(source / "sessions" / PRIOR)
    first = Message.user("retain my request")
    await journal.append_message(first, producer_command_id="stale")
    await journal.append_message(Message.assistant("already summarized" + "x" * 80_000))
    aside = CustomMessage(custom_type="session_state", details={"text": "earlier harness status"})
    anchor = CustomMessage(
        custom_type="skill_prompt" if case == "skill" else WAKE_PROMPT_MESSAGE_TYPE,
        details={"text": "do not reissue"},
    )
    await journal.append_message(aside)
    await journal.append_message(anchor)
    preserved = [{"id": first.id, "text": first.text}]
    if case == "aside":
        preserved.append({"id": aside.id, "text": aside.details["text"]})
    elif case == "rendered":
        injected = Message.user("earlier harness status", provider_payload=injection_payload())
        await journal.append_message(injected)
        preserved.append({"id": injected.id, "text": injected.text})
    elif case == "duplicate":
        await journal.append_message(first)
    last = Message.user("last real question")
    if case not in ("empty", "forward"):
        await journal.append_message(last)
        await journal.append_message(Message.assistant("last real response"))
    cut = last.id if case in ("aside", "rendered", "forward") else anchor.id
    await journal.append_compaction(
        "summary",
        "absent" if case == "missing" else cut,
        10000,
        preserved_user_turns=preserved,
        preserved_turns_shed=2 if case == "aside" else 0,
    )
    if case == "forward":  # harness_import can place the first retained row after the marker
        await journal.append_message(last)
        await journal.append_message(Message.assistant("last real response"))
    await journal.append_message(Message.user("after compaction"))
    await journal.append_custom("wake_schedules", {"schedules": [{"id": "ignored"}]})
    journal.flush()
    archive = build_session_seed_archive(source, PRIOR, tmp_path / "seed")
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    ok = runner.restore_session_transcript_archive(
        archive.path, cfg, PRIOR, run_token="", session_only_seed=True
    )
    folder = cfg / "sessions" / PRIOR
    if case in ("missing", "duplicate"):
        assert not ok and not folder.exists()
        return
    assert ok

    def no_model(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("a restore must not start a model turn")

    resumed = Session(
        model=ModelSpec(provider="test", model_id="offline", context_window=100000),
        stream_fn=no_model,
        tools=[],
        transcript=Transcript(folder),
        session_id=PRIOR,
        system_blocks_provider=lambda: ["stable"],
    )
    # The real owner hook binds the queue; an unattached Session has none.
    owner = ServingSessionHandle(
        resumed, asyncio.get_running_loop(), cwd=str(tmp_path), config_dir=cfg, cloud_owner=True
    )
    try:
        context = list(resumed.history())
        assert not resumed.ask_queue().records()
        assert not owner._approval_grant().auto
    finally:
        await owner.dispose()
    assert isinstance(context[0], CustomMessage) and context[0].custom_type == "compaction_summary"
    assert all(isinstance(m, Message) for m in context[1:])
    messages = [m for m in context if isinstance(m, Message)]
    expected = [first.text]
    if case != "empty":
        expected += [last.text, "last real response"]
    expected.append("after compaction")
    assert [m.text for m in messages if elision_counts_of(m) == (0, 0)] == expected
    assert sum(elision_counts_of(m)[1] for m in messages) == {"aside": 3, "rendered": 1}.get(
        case, 0
    )
    assert not any((cfg / kind / f"{PRIOR}.json").exists() for kind in ("wakes", "monitors"))
    raw = (folder / "transcript.jsonl").read_text()
    assert all(text not in raw for text in ("earlier harness status", "do not reissue", "stale"))
    assert "already summarized" in raw  # audit scrollback survives outside the active window


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", ["absent", "cleared", "current"])
async def test_paired_checkpoint_never_backfills_from_the_laptop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: str
) -> None:
    # Both services keep returning the original copy metadata after Cloud has
    # checkpointed. In particular, deleting the last row removes the index.
    boot = _bootstrap()
    del boot["session_config"]["seed"]["session_only_snapshot_id"]
    boot["active_generation"] = 2
    session = tmp_path / "cloud" / PRIOR
    history = Transcript(session)
    await history.append_message(Message.user("cloud history"))
    if rows != "absent":
        await history.append_custom(
            "wake_schedules",
            {"schedules": [{"id": "w2", "message": "next", "next_due_at": 4102444800000}]},
        )
        monitor = {
            "id": "m2",
            "name": "new",
            "tool": "offline",
            "cwd": "/home/laptop-only/missing-project",
            "arguments": {},
            "every_ms": 60000,
        }
        await history.append_custom("monitor_schedules", {"monitors": [monitor]})
    if rows == "cleared":
        await history.append_custom("wake_schedules", {"schedules": []})
        await history.append_custom("monitor_schedules", {"monitors": []})
    history.flush()
    workspace = tmp_path / "source"
    workspace.mkdir()
    archives = {
        "workspace": runner.build_workspace_archive(workspace, tmp_path / "ws"),
        "session": runner.build_session_archive(session.parent, PRIOR, tmp_path / "ss"),
    }
    for kind, archive in archives.items():
        boot["latest_snapshot"][kind + "_snapshot_id"] = str(uuid.uuid4())
        boot["latest_snapshot"][kind + "_sha256"] = archive.sha256

    async def download(*, kind: str, **kwargs: Any) -> Path:
        return archives[kind].path

    supervisor = runner.CloudRunnerSupervisor(
        workspace_root=tmp_path / "workspace", config_dir=tmp_path / "cfg", start_servers=False
    )
    monkeypatch.setattr(supervisor, "_download_snapshot_archive", download)
    assert await supervisor._step4_restore_snapshots(boot) == "restored"
    supervisor._apply_seed_indexes(boot)
    restored = Transcript(supervisor.config_dir / "sessions" / PRIOR, read_only=True)
    (message,) = restored.build_llm_history()
    assert isinstance(message, Message) and message.text == "cloud history"
    for kind, key, current in (("wakes", "schedules", "w2"), ("monitors", "monitors", "m2")):
        index = supervisor.config_dir / kind / f"{PRIOR}.json"
        if rows == "current":
            entry = json.loads(index.read_bytes())
            assert [row["id"] for row in entry[key]] == [current]
            if kind == "monitors":
                assert entry[key][0]["cwd"] == entry["cwd"]
                assert entry[key][0]["next_due_at"] is None  # cold baseline, not a fired check
        else:
            assert not index.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["missing", "wrong", "unavailable", "timeout"])
@pytest.mark.parametrize("marked", [True, False])
async def test_no_second_start_when_resume_is_unconfirmed(outcome: str, marked: bool) -> None:
    boot = _bootstrap()
    if not marked:
        del boot["session_config"]["seed"]["session_only_snapshot_id"]
        boot["latest_snapshot"].update(workspace_snapshot_id=REPLACEMENT, workspace_sha256="0" * 64)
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
                bootstrap={**boot, "cloud_session_id": "cloud-1"},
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
        "unmarked_partial",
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
    elif case in ("unmarked", "unmarked_partial"):
        del seed["session_only_snapshot_id"]
        if case == "unmarked_partial":
            latest.update(workspace_snapshot_id=REPLACEMENT, workspace_sha256="0" * 64)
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
            if case in ("unmarked", "unmarked_partial"):
                # The recovery service has no marker. Even a dormant journal
                # must not arm the laptop schedules when opened by the daemon.
                dormant = Transcript(supervisor.config_dir / "sessions" / PRIOR, read_only=True)
                question, reply = dormant.build_llm_history()
                assert isinstance(question, Message) and question.text == "original question"
                assert isinstance(reply, Message) and reply.text == "original reply"
                for kind in ("wake", "monitor"):
                    assert dormant.latest_custom(kind + "_schedules") is None
                    assert not (supervisor.config_dir / (kind + "s") / f"{PRIOR}.json").exists()
            if case not in ("original", "offline_copy"):
                assert state == "history_only"
                with pytest.raises(runner.RunnerBootError):
                    await supervisor._step8_start_session_and_drain(boot)
                assert not any(captured.values())
                assert not control.posts
                return
            active = await supervisor._step8_start_session_and_drain(boot)
            assert control.posts[-1][1]["daemon_session_id"] == active
            assert not captured["commands"]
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
