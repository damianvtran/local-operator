from __future__ import annotations

import asyncio
import copy

import pytest

from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext
from local_operator.music import jobs as music_jobs
from local_operator.tools import music_tool
from local_operator.tools.registry import create_tools


@pytest.mark.asyncio
async def test_real_registry_detaches_and_explicit_cancel_retains_one_observer(monkeypatch):
    entered = asyncio.Event()
    observed_again = asyncio.Event()
    actions = []
    records = []
    disposed = False
    manager = AsyncJobManager()

    class Client:
        def __init__(self, **kwargs):
            pass

        async def request(self, action, **kwargs):
            actions.append(action)
            if action == "models":
                return {
                    "models": [
                        {"id": "radient/music", "enabled": True, "operations": {"compose": True}}
                    ]
                }
            if action == "generate":
                return {
                    "tracks": [
                        {
                            "id": "paid-child",
                            "settled": False,
                            "status": "IN_PROGRESS",
                            "variant_index": 0,
                        }
                    ]
                }
            if action == "cancel":
                return {"request_id": "paid-child", "requested": True, "vendor_stopped": False}
            if action == "status":
                if actions.count("status") > 1:
                    observed_again.set()
                entered.set()
                await asyncio.Event().wait()
            raise AssertionError(action)

        async def close(self):
            pass

    async def journal(record):
        records.append(copy.deepcopy(record))

    context = ToolContext(
        jobs=manager,
        journal_music_job=journal,
        session_id="synthetic-session",
        session_disposed=lambda: disposed,
    )
    monkeypatch.setattr(music_tool, "radient_available", lambda root: True)
    monkeypatch.setattr(music_tool, "MusicClient", Client)
    original_runner = music_jobs.runner
    monkeypatch.setattr(
        music_tool,
        "runner",
        lambda ctx, record: original_runner(ctx, record, client_factory=Client),
    )
    # The cancel handler's successor must use the same offline transport too.
    monkeypatch.setattr(
        music_jobs,
        "runner",
        lambda ctx, record: original_runner(ctx, record, client_factory=Client),
    )
    tools = create_tools(context, enabled=["generate_music", "modify_music", "music_status"])
    assert {tool.name for tool in tools} == {"generate_music", "modify_music", "music_status"}
    result = await music_tool.execute_generate_music(
        "call-id",
        {"prompt": "Piano", "duration_ms": 3000},
        None,
        None,
        context,
    )
    assert not result.is_error
    assert result.details is not None
    job_id = result.details["job_id"]
    job = manager.get(job_id)
    assert job is not None
    assert job.type == "music"
    await asyncio.wait_for(entered.wait(), timeout=2)
    assert await manager.cancel(job_id)
    await asyncio.wait_for(observed_again.wait(), timeout=2)
    assert actions.count("generate") == 1
    assert actions.count("cancel") == 1
    assert records[-1]["cancellation"][0]["vendor_stopped"] is False
    assert len([job for job in manager.list() if job.status == "running"]) == 1
    disposed = True
    await manager.dispose()
    assert actions.count("cancel") == 1


def test_reduced_hosts_do_not_advertise_unusable_music_tools(monkeypatch):
    monkeypatch.setattr(music_tool, "radient_available", lambda root: True)
    assert music_tool.build_generate_music_tool(ToolContext()) is None
    assert music_tool.build_modify_music_tool(ToolContext()) is None
    assert music_tool.build_music_status_tool(ToolContext()) is None


@pytest.mark.asyncio
async def test_real_journal_recovery_uses_newest_snapshot(tmp_path, monkeypatch):
    from local_operator.session.transcript import Transcript, read_custom_entries

    transcript = Transcript(tmp_path / "synthetic-session")
    for state, watcher in [("registered", "old"), ("running", "current"), ("completed", "final")]:
        await transcript.append_custom(
            music_jobs.CUSTOM_TYPE,
            {
                "job": "paid-job",
                "state": state,
                "watcher": watcher,
                "cancellation_requested": state != "registered",
                "artifacts": [state],
            },
        )
    entries = read_custom_entries(transcript.directory, music_jobs.CUSTOM_TYPE)
    assert [entry.payload["details"]["state"] for entry in entries] == [
        "completed",
        "running",
        "registered",
    ]
    latest = music_jobs.read_records(transcript.directory)["paid-job"]
    assert latest["watcher"] == "final"
    assert latest["cancellation_requested"] is True
    assert latest["artifacts"] == ["completed"]
    monkeypatch.setattr(
        music_jobs, "register_observer", lambda *args: pytest.fail("terminal job re-armed")
    )
    await music_jobs.recover(ToolContext(session_dir=str(transcript.directory)))


@pytest.mark.asyncio
async def test_all_failed_receipt_stays_terminal_on_real_journal_recovery(tmp_path, monkeypatch):
    from local_operator.session.transcript import Transcript, read_custom_entries

    transcript = Transcript(tmp_path / "synthetic-session")

    async def journal(record):
        await transcript.append_custom(music_jobs.CUSTOM_TYPE, record)

    class Client:
        def __init__(self, **kwargs):
            pass

        async def request(self, *args, **kwargs):
            pytest.fail("settled failure must not resubmit or poll")

        async def close(self):
            pass

    context = ToolContext(session_dir=str(transcript.directory), journal_music_job=journal)
    record = {
        "job": "failed-job",
        "state": "running",
        "tracks": [
            {
                "id": "paid-child",
                "settled": True,
                "status": "FAILED",
                "error_type": "provider_failed",
            }
        ],
    }
    with pytest.raises(RuntimeError, match="music_no_playable_results"):
        await music_jobs.runner(context, record, client_factory=Client)(
            "watcher", None, lambda report: None
        )
    # Assert the actual newest append independently of the reader regression.
    newest = read_custom_entries(transcript.directory, music_jobs.CUSTOM_TYPE)[0]
    assert newest.payload["details"]["state"] == "failed"
    assert music_jobs.read_records(transcript.directory)["failed-job"]["state"] == "failed"
    monkeypatch.setattr(
        music_jobs, "register_observer", lambda *args: pytest.fail("settled failure re-armed")
    )
    await music_jobs.recover(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [True, False])
async def test_definitive_refusal_is_terminal_only_unknown_submit_replays(refused):
    from local_operator.clients._http import APIError

    records, calls = [], []

    async def journal(record):
        records.append(copy.deepcopy(record))

    class Client:
        def __init__(self, **kwargs):
            pass

        async def request(self, action, **kwargs):
            calls.append((action, kwargs["key"]))
            raise APIError("denied" if refused else "lost", status_code=402 if refused else None)

        async def close(self):
            pass

    record = {"job": "j", "key": "stable", "state": "registered", "params": {}}
    ctx = ToolContext(journal_music_job=journal)
    with pytest.raises(APIError):
        await music_jobs.runner(ctx, record, client_factory=Client)("w", None, lambda _: None)
    assert records[-1]["state"] == ("failed" if refused else "interrupted")
    if not refused:
        with pytest.raises(APIError):
            await music_jobs.runner(ctx, records[-1], client_factory=Client)(
                "w2", None, lambda _: None
            )
        assert calls == [("generate", "stable")] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [401, 402])
@pytest.mark.parametrize("legacy", [True, False])
async def test_replay_refusal_preserves_ambiguous_purchase(monkeypatch, tmp_path, refusal, legacy):
    from local_operator.clients._http import APIError
    from local_operator.session.transcript import Transcript

    transcript = Transcript(tmp_path / "replay")
    manager = AsyncJobManager()
    keys = []

    async def journal(row):
        await transcript.append_custom(music_jobs.CUSTOM_TYPE, row)

    async def request(self, action, **kwargs):
        assert action == "generate"
        keys.append(kwargs["key"])
        if len(keys) == 1:
            raise APIError("cannot observe yet", status_code=refusal)
        return {"tracks": [dict(id="paid", status="FAILED", settled=True)]}

    monkeypatch.setattr(music_jobs.MusicClient, "request", request)
    record: dict[str, object] = dict(job="j", key="stable", state="interrupted", params={})
    if not legacy:
        record["submit_started"] = True
    await journal(record)
    context = ToolContext(
        jobs=manager, session_dir=str(transcript.directory), journal_music_job=journal
    )
    try:
        for _ in range(2):
            await music_jobs.recover(context)
            watcher = music_jobs.read_records(transcript.directory)["j"]["watcher"]
            await manager.settled_event(watcher).wait()
            row = music_jobs.read_records(transcript.directory)["j"]
            if len(keys) == 1:
                assert row["state"] == "interrupted" and row["submit_started"]
        assert keys == ["stable", "stable"]
        assert music_jobs.read_records(transcript.directory)["j"]["tracks"][0]["id"] == "paid"
    finally:
        await manager.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["original", "alias", "manager", "dispose", "unknown"])
async def test_stop_before_resumed_runner_enters(monkeypatch, tmp_path, stop):
    from local_operator.session.transcript import Transcript

    transcript = Transcript(tmp_path / "resumed")
    manager = AsyncJobManager()
    calls = []

    async def journal(row):
        await transcript.append_custom(music_jobs.CUSTOM_TYPE, row)

    async def request(self, action, **kwargs):
        calls.append((action, kwargs))
        if action == "status":
            await asyncio.Event().wait()
        assert action == "cancel"
        return {"requested": True}

    monkeypatch.setattr(music_jobs.MusicClient, "request", request)
    ctx = ToolContext(
        jobs=manager, session_dir=str(transcript.directory), journal_music_job=journal
    )
    tracks = [] if stop == "unknown" else [{"id": "paid"}]
    await journal(dict(job="original", state="interrupted", tracks=tracks, params={}, key="stable"))
    try:
        result = await music_tool.execute_music_status(
            "view", {"job_id": "original"}, None, None, ctx
        )
        assert result.details is not None
        alias = result.details["watcher"]
        assert music_jobs.read_records(transcript.directory)["original"]["watcher"] == alias
        if stop == "dispose":
            await manager.dispose()
            assert not calls
            return
        if stop == "manager":
            assert await manager.cancel(alias)
        else:
            result = await music_tool.execute_music_status(
                "stop",
                {"job_id": alias if stop == "alias" else "original", "action": "cancel"},
                None,
                None,
                ctx,
            )
            assert not result.is_error
        row = music_jobs.read_records(transcript.directory)["original"]
        if stop == "unknown":
            assert row["cancellation_requested"] and row["key"] == "stable"
            await music_jobs.recover(ctx)
            assert not calls and not any(j.status == "running" for j in manager.list())
            return
        assert calls == [("cancel", {"body": {"request_id": "paid"}})]
        assert row["cancellation_requested"] and row["watcher"] != alias
        assert [j.id for j in manager.list() if j.status == "running"] == [row["watcher"]]
    finally:
        await manager.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["prestart", "journal", "teardown", "unsupported"])
async def test_detached_registration_cannot_race_cancel_or_refusal(monkeypatch, mode):
    manager = AsyncJobManager()
    seen, records = [], []
    running = asyncio.Event()

    class Client:
        def __init__(self, **kwargs):
            pass

        async def request(self, action, **kwargs):
            seen.append(action)
            if action == "models":
                return {
                    "models": [
                        {"id": "radient/music", "enabled": True, "operations": {"compose": True}}
                    ]
                }
            if action == "generate":
                return {"tracks": [{"id": "aud_live", "status": "IN_PROGRESS"}]}
            if action == "status":
                running.set()
                await asyncio.Event().wait()
            return {}

        async def close(self):
            pass

    async def journal(record):
        if mode == "journal" and not records:
            await asyncio.sleep(0)
            raise OSError("no journal")
        records.append(copy.deepcopy(record))

    monkeypatch.setattr(music_tool, "MusicClient", Client)
    runner = music_jobs.runner
    for module in [music_tool, music_jobs]:
        monkeypatch.setattr(
            module, "runner", lambda ctx, record: runner(ctx, record, client_factory=Client)
        )
    ctx = ToolContext(jobs=manager, journal_music_job=journal)
    args = dict(prompt="strings", duration_ms=5000)
    if mode == "unsupported":
        args = dict(
            duration_ms=5000,
            sections=[
                dict(
                    kind="generate",
                    duration_ms=5000,
                    source=dict(request_id="aud_a"),
                    range=dict(start_ms=0, end_ms=1000),
                )
            ],
        )
    try:
        result = await music_tool.execute_generate_music("test", args, None, None, ctx)
        if mode in {"unsupported", "journal"}:
            assert result.is_error and not any(j.status == "running" for j in manager.list())
        elif mode == "prestart":
            assert result.details is not None
            await manager.cancel(result.details["job_id"])
            assert records[-1]["state"] == "failed"
        else:
            await asyncio.wait_for(running.wait(), timeout=2)
            await manager.dispose()
            assert records[-1]["state"] == "interrupted"
            assert seen == ["models", "generate", "status"]
            return
        assert seen == ["models"]
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_cancel_during_credential_resolution_never_sends(monkeypatch):
    from local_operator.music.client import MusicClient

    started = asyncio.Event()
    manager, records = AsyncJobManager(), []

    async def auth(*_):
        started.set()
        await asyncio.Event().wait()

    async def write(row):
        records.append(row)

    monkeypatch.setattr("local_operator.music.client.resolve_radient_credential", auth)
    ctx = ToolContext(jobs=manager, journal_music_job=write)
    record = dict(state="registered", key="one", params={})
    job = manager.register(
        type="music", label="m", run=music_jobs.runner(ctx, record, client_factory=MusicClient)
    )
    record["job"] = job
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await manager.cancel(job)
        assert len(manager.list()) == 1 and records[-1]["state"] == "failed"
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_interrupted_first_poll_retains_second_child_identity_and_receipt():
    from pathlib import Path
    from types import SimpleNamespace

    records, updates = [], []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def request(self, action, request_id):
            if request_id == "aud_one":
                raise OSError("lost status")
            # The single-track response has no batch context; its Go index defaults to zero.
            return {
                "tracks": [
                    dict(
                        id="aud_two",
                        variant_index=0,
                        status="COMPLETED",
                        settled=True,
                        artifacts=[dict(id="a", role="full_mix", duration_seconds=0.12)],
                    )
                ]
            }

        async def download(self, artifact):
            data = (Path(__file__).parents[2] / "fixtures/audio/tone.mp3").read_bytes()
            return SimpleNamespace(content_type="audio/mpeg", data=data)

        async def close(self):
            pass

    async def journal(row):
        records.append(row)

    ctx = ToolContext(journal_music_job=journal)
    record = dict(
        job="j",
        params={},
        state="running",
        tracks=[dict(id="aud_one", variant_index=0), dict(id="aud_two", variant_index=1)],
    )
    with pytest.raises(RuntimeError, match="source.request_id=aud_two"):
        await music_jobs.runner(ctx, record, client_factory=Client)("obs", None, updates.append)
    assert records[-1]["state"] == "interrupted"
    receipt = updates[-1]["music_receipt"]
    assert receipt["tracks"][1]["variant_index"] == receipt["artifacts"][0]["variant_index"] == 1
