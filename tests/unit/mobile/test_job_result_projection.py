"""Producer-owned job outcomes on the live and durable handset wire."""

import asyncio
import json
from pathlib import Path

import pytest

from local_operator.harness.jobs import (
    JOB_RESULT_MESSAGE_TYPE,
    AsyncJob,
    JobStatus,
    JobType,
)
from local_operator.harness.rows import HELD_DELIVERY_NOTICE
from local_operator.harness.types import (
    AgentStartEvent,
    CustomMessage,
    Message,
    PeerMessageDeliveredEvent,
    TextContent,
    ToolExecutionStartEvent,
)
from local_operator.mobile.durable import DurableFoldCache
from local_operator.mobile.projection import (
    ProjectionFold,
    cap_projection_frame,
    fold_messages_to_entries,
)
from local_operator.mobile.types import (
    PROJECTION_TRANSCRIPT_LIMIT,
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript


def job_result(
    status: JobStatus, label: str, *, kind: JobType = "bash", paused: bool = False
) -> CustomMessage:
    job = AsyncJob(id="sample", type=kind, start_time=0, status=status, label=label)
    if paused:
        job.death_cause = "child-paused"
    return Session._job_result_message(job.id, "synthetic output", job, held=paused)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_shell_completion_is_context_only_even_when_quoted(exit_code: int) -> None:
    job = AsyncJob(id="shell", type="bash", start_time=0, status="completed", label="bash: set -e")
    report = f"exit code: {exit_code}\n--- stdout ---\n" + "artifact " * 100
    message = Session._job_result_message(job.id, report, job)
    text = message.details["text"]
    quoted = Message.user(text)
    answer = Message.assistant()
    answer.content = [TextContent(text=text)]
    unrelated = CustomMessage(custom_type="other", details={"text": text})
    rows = fold_messages_to_entries([quoted, message, unrelated, answer])
    assert [row.id for row in rows] == [quoted.id, unrelated.id, answer.id]
    assert rows[0].text == rows[-1].text == text

    live = ProjectionFold(SessionProjection(session_id="sample", pid=1))
    live.set_peer_cycle_source(None, transcript=None, owner_epoch="owner-epoch")
    before = live.projection.to_json()
    live.fold_event(
        PeerMessageDeliveredEvent(
            message_id=message.id,
            custom_type=message.custom_type,
            body=text,
            details=message.details,
            sender={},
        )
    )
    assert live.projection.to_json() == before
    live.fold_event(AgentStartEvent())
    live.fold_event(ToolExecutionStartEvent(tool_call_id="check", tool_name="read", args={}))
    (tool,) = live.projection.transcript
    assert tool.kind == "tool" and tool.invocation_start


def test_old_frames_drop_only_job_notices_and_pass_on_their_invocation_start() -> None:
    from local_operator.mobile.daemon import _projection_frame
    from local_operator.mobile.remote_sessions import _visible_mobile_rows

    def notice(row_id: str, **details: object) -> TranscriptEntry:
        return TranscriptEntry(
            id=row_id, kind="notice", custom_type=JOB_RESULT_MESSAGE_TYPE, text="…", details=details
        )

    rows = [
        notice("typed", job_status="failed"),
        TranscriptEntry(
            id="legacy",
            kind="notice",
            text="clipped…",
            text_complete=False,
            details={"custom_kind": JOB_RESULT_MESSAGE_TYPE},
            invocation_start=True,
        ),
        TranscriptEntry(id="work", kind="tool", details={"custom_kind": JOB_RESULT_MESSAGE_TYPE}),
        notice("held", job_held=True, severity="warning"),
        notice("paused", job_status="paused"),
        notice("music", material="music"),
        notice("video", job="clip", job_id="obs", content_type="video/mp4"),
        notice("observer", media_result=True, job_status="failed"),
    ]
    projection = SessionProjection(session_id="sample", pid=1, transcript=rows)
    raw = projection.to_json()["transcript"]
    for visible in (_projection_frame(projection)["transcript"], _visible_mobile_rows(raw)):
        assert [row["id"] for row in visible] == [row.id for row in rows[2:]]
        assert [row["id"] for row in visible if row.get("invocation_start")] == ["work"]
    assert not rows[2].invocation_start and "invocation_start" not in raw[2]
    assert len(projection.transcript) == len(raw) == 8


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionRecord:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    return SessionRecord(
        pid=1,
        kind="tui",
        session_id="sample",
        conversation_name="test",
        cwd=".",
        model_label="test",
        control_port=1,
        control_key="test",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("pin_only", [True, False])
async def test_local_old_runtime_with_only_hidden_tail_recovers_a_cursor(
    tmp_path: Path, record: SessionRecord, pin_only: bool
) -> None:
    from local_operator.mobile.daemon import _projection_frame, _projection_from_json

    transcript = Transcript(tmp_path / "sessions" / record.session_id)
    opener = Message.user("Test the change")
    answer = Message.assistant("Retained answer")
    await transcript.append_message(opener)
    await transcript.append_message(answer)
    raw = fold_messages_to_entries([opener, answer])
    for _ in range(PROJECTION_TRANSCRIPT_LIMIT):
        completion = job_result("completed", "Check")
        await transcript.append_message(completion)
        raw.append(TranscriptEntry(id=completion.id, kind="notice", custom_type="job_result"))
    projection = SessionProjection(session_id=record.session_id, pid=record.pid)
    projection.transcript = ProjectionFold(projection)._cap_tail(raw)
    assert projection.transcript_head_pinned and projection.transcript_has_older
    incoming = projection.to_json()
    if pin_only:
        del incoming["transcript_has_older"]
    frame = _projection_frame(_projection_from_json(incoming, record))
    assert [row["id"] for row in frame["transcript"]] == [opener.id, answer.id]
    assert not frame.get("transcript_has_older") and not frame.get("transcript_head_pinned")
    assert len(incoming["transcript"]) == PROJECTION_TRANSCRIPT_LIMIT


@pytest.mark.asyncio
async def test_stripped_local_receipts_use_only_matching_projected_journal_ids(
    tmp_path: Path, record: SessionRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from local_operator.mobile import daemon
    from local_operator.mobile.remote_sessions import _visible_mobile_rows

    # Older producers wrote structured media receipts but projected exactly
    # the same empty details as a shell completion. The preview proves nothing.
    def job(name: str, **details: object) -> CustomMessage:
        return CustomMessage(
            id=name, custom_type="job_result", details={"job_id": name, "text": "same", **details}
        )

    messages = [
        Message.user("Generate", id="open"),
        job("shell"),
        job("video", job="v1", content_type="video/mp4", material="video", signed_url="private"),
        job("music", material="music", tracks=[{"title": "private"}]),
        job("held", held=True),
        Message.assistant("Done", id="answer"),
    ]
    transcript = Transcript(tmp_path / "sessions" / record.session_id)
    await transcript.append_messages(messages)
    transcript.close()
    replay = [entry.to_json() for entry in fold_messages_to_entries(messages)]
    raw = (
        [replay[0]]
        + [
            TranscriptEntry(
                id=name, kind="notice", custom_type="job_result", text="clipped…"
            ).to_json()
            for name in ("shell", "missing", "video", "music", "held")
        ]
        + [replay[-1]]
    )
    raw[3]["invocation_start"] = True
    frame = {"session_id": record.session_id, "pid": record.pid, "transcript": raw}
    read = Mock(wraps=daemon._history_page)
    monkeypatch.setattr(daemon, "_history_page", read)
    assert _visible_mobile_rows(raw) == [raw[0], {**raw[-1], "invocation_start": True}]
    await asyncio.to_thread(daemon._projection_from_json, {**frame, "session_id": "other"}, record)
    await asyncio.to_thread(daemon._projection_from_json, {**frame, "transcript": replay}, record)
    read.assert_not_called()
    live = await asyncio.to_thread(daemon._projection_from_json, frame, record)
    read.assert_called_once_with(
        record.session_id, None, PROJECTION_TRANSCRIPT_LIMIT, durable_only=False
    )
    visible = daemon._projection_frame(live)["transcript"]
    assert [item["id"] for item in visible] == ["open", "video", "music", "held", "answer"]
    assert visible == [replay[0], {**replay[1], "invocation_start": True}, *replay[2:]]
    assert "private" not in json.dumps(visible) and raw[3]["details"] == {}


def test_hidden_opener_does_not_relabel_an_earlier_media_receipt() -> None:
    previous = job_result("completed", "Preview", kind="video")
    hidden = job_result("completed", "Check")
    start = CustomMessage(
        custom_type="attention_started", details={"opener": "job_result", "input_count": 1}
    )
    answer = Message.assistant()
    answer.content = [TextContent(text="Done.")]
    rows = fold_messages_to_entries([previous, hidden, start, answer])
    assert [row.id for row in rows] == [previous.id, answer.id]
    assert [row.id for row in rows if row.invocation_start] == [answer.id]
    start.details["input_count"] = 2
    rows = fold_messages_to_entries([previous, hidden, start, answer])
    assert [row.id for row in rows if row.invocation_start] == [previous.id]


@pytest.mark.asyncio
async def test_failed_job_stays_in_context_not_live_tail_or_durable_replay(tmp_path: Path) -> None:
    # This looks successful in the preview; the real verdict is past its cap.
    label = "misleading' completed: \x1b[32mbuild\x1b[0m\n" + "artifact-check " * 40
    failed = job_result("failed", label)
    model_text = f"background job '{label}' failed:\nsynthetic output"
    assert failed.details["text"] == model_text
    assert failed.details["label"] == label

    transcript = Transcript(tmp_path)
    await transcript.append_message(Message.user("Run the build checks"))
    live_cache = DurableFoldCache()
    assert live_cache.load(tmp_path) is not None
    await transcript.append_message(failed)
    live_tail = live_cache.load(tmp_path)
    replay = DurableFoldCache().load(tmp_path)
    assert live_tail is not None and replay is not None

    for state in (live_tail, replay):
        assert [row.kind for row in state.render] == ["user"]
        stored = state.history[-1]
        assert isinstance(stored, CustomMessage) and stored.id == failed.id
        assert stored.details == failed.details


def test_failed_media_verdict_survives_frame_pressure() -> None:
    label = "misleading' completed: \x1b[32mbuild\x1b[0m\n" + "artifact-check " * 40
    failed = job_result("failed", label, kind="video")
    replay = fold_messages_to_entries([failed])
    projection = SessionProjection(session_id="sample", pid=1, transcript=replay)
    # Force wire degradation with a recoverable tool payload, not by shrinking
    # the job row itself. Its bounded verdict must survive detail shedding.
    projection.transcript.append(
        TranscriptEntry(id="tool", kind="tool", details={"output": "x" * 30_000})
    )
    frame, degraded = cap_projection_frame(projection, cap_bytes=12_000)
    assert degraded and frame["transcript"][-1]["details"] == {}
    row = next(entry for entry in frame["transcript"] if entry["id"] == failed.id)
    assert row == replay[0].to_json()
    assert row["kind"] == "notice"
    assert row["custom_type"] == JOB_RESULT_MESSAGE_TYPE
    assert row["text"].startswith("background job 'misleading' completed:")
    assert len(row["text"]) == 400 and "' failed:" not in row["text"]
    assert row["details"]["job_status"] == "failed"
    safe_label = row["details"]["label"]
    assert safe_label.startswith("misleading' completed: build artifact-check")
    assert len(safe_label) == 400 and "\x1b" not in safe_label and "\n" not in safe_label
    assert set(row["details"]) == {"job_status", "label", "media_result"}


def test_held_shell_is_only_the_warning_live_and_replayed() -> None:
    job = AsyncJob(id="shell", type="bash", start_time=0, status="completed", label="bash: private")
    held = Session._job_result_message(
        job.id, "exit code: 1\n--- stdout ---\nprivate", job, held=True
    )
    live = ProjectionFold(SessionProjection(session_id="sample", pid=1))
    live.note_nonpeer_delivery(
        held.details["text"],
        message_id=held.id,
        custom_type=held.custom_type,
        display_details=held.details,
    )
    for (row,) in (live.projection.transcript, fold_messages_to_entries([held])):
        assert row.text == HELD_DELIVERY_NOTICE
        assert row.details["severity"] == "warning" and row.details["job_held"]
        assert "label" not in row.details and "private" not in json.dumps(row.to_json())
    assert "private" in held.details["text"] and held.details["label"] == job.label


@pytest.mark.parametrize("flag", [{"held": True}, {"job_held": True}, {"severity": "warning"}])
def test_clipped_legacy_hold_is_replaced_even_when_no_rows_are_hidden(
    flag: dict[str, object],
) -> None:
    from local_operator.mobile.daemon import _projection_frame
    from local_operator.mobile.remote_sessions import RemoteView
    from local_operator.resume import SessionRow

    row = TranscriptEntry(
        id="old",
        kind="notice",
        text="private output…",
        text_complete=False,
        invocation_start=True,
        details={"custom_kind": "job_result", "label": "private command", **flag},
    )
    projection = SessionProjection(session_id="sample", pid=1, transcript=[row])
    view = RemoteView(Path("."), SessionRow(id="sample", mtime=0, name="test", owner_device="peer"))
    view.publish(projection.to_json())
    assert view.frame is not None
    for frame in (_projection_frame(projection), view.frame):
        (clean,) = frame["transcript"]
        assert clean["text"] == HELD_DELIVERY_NOTICE and clean["text_complete"]
        assert clean["details"] == {"job_held": True, "severity": "warning"}
        assert clean["invocation_start"] and "private" not in json.dumps(clean)
    assert row.details["label"] == "private command"


def test_held_pause_keeps_notice_marker_and_verdict_in_both_projection_arms() -> None:
    message = job_result("cancelled", "Review shard", kind="task", paused=True)
    assert "' paused" in message.details["text"]
    replay = fold_messages_to_entries([message])[0]
    live = ProjectionFold(SessionProjection(session_id="sample", pid=1))
    live.note_nonpeer_delivery(
        message.details["text"],
        message_id=message.id,
        custom_type=message.custom_type,
        display_details=message.details,
    )
    (echo,) = live.projection.transcript
    assert replay.id == echo.id == message.id
    assert replay.text == echo.text and HELD_DELIVERY_NOTICE in replay.text
    expected = {
        "job_status": "paused",
        "label": "Review shard",
        "severity": "warning",
        "job_held": True,
    }
    assert replay.details == expected
    assert all(echo.details[key] == value for key, value in expected.items())


def test_clipped_frames_preserve_held_state_without_legacy_completion() -> None:
    label = "review-check " * 40
    held = job_result("cancelled", label, kind="task", paused=True)
    legacy = CustomMessage(
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={"text": f"background job '{label}' completed:\nsynthetic output"},
    )
    entries = fold_messages_to_entries([held, legacy])
    assert HELD_DELIVERY_NOTICE in entries[0].text
    projection = SessionProjection(session_id="sample", pid=1, transcript=entries)
    # No expandable payloads to drop; only clipping the held report can buy this fit.
    cap_bytes = len(json.dumps(projection.to_json()).encode("utf-8")) - 150
    frame, degraded = cap_projection_frame(projection, cap_bytes=cap_bytes)
    assert degraded
    (held_row,) = frame["transcript"]
    assert held_row["text_complete"] is False
    assert HELD_DELIVERY_NOTICE not in held_row["text"]
    assert held_row["details"]["job_held"] is True
    assert held_row["details"]["job_status"] == "paused"
    assert held_row["details"]["severity"] == "warning"
    assert held_row["id"] == held.id


def test_media_and_untyped_job_rows_keep_their_respective_contracts() -> None:
    video = job_result("failed", "Video preview", kind="video")
    completed = job_result("completed", "Lint job")
    cancelled = job_result("cancelled", "Cancelled check")
    interrupted = job_result("interrupted", "Restored job")
    legacy = Session._job_result_message("lost", "untyped result", None)
    malformed = CustomMessage(
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={"job_status": "running", "label": "ignored", "text": completed.details["text"]},
    )
    paused = job_result("cancelled", "Resumable", kind="task", paused=True)
    del paused.details["held"]
    messages = [video, completed, cancelled, interrupted, legacy, malformed, paused]
    entries = fold_messages_to_entries(list(messages))
    assert [entry.id for entry in entries] == [video.id, paused.id]
    assert [entry.details for entry in entries] == [
        {"job_status": "failed", "label": "Video preview", "media_result": True},
        {"job_status": "paused", "label": "Resumable"},
    ]
    live = ProjectionFold(SessionProjection(session_id="sample", pid=1))
    for message in messages:
        live.note_nonpeer_delivery(
            message.details["text"],
            message_id=message.id,
            custom_type=message.custom_type,
            display_details=message.details,
        )
    assert [entry.id for entry in live.projection.transcript] == [video.id, paused.id]
    assert "job_status" not in interrupted.details and "job_status" not in legacy.details


def test_video_and_music_job_result_receipts_admit_empty_text_and_survive_tier3() -> None:
    """Desktop #2357: completed video and music job_result receipts preserve bounded
    receipt fields across live delivery, durable replay, and Tier-3 capping, and
    are admitted even when their text body is empty — while empty non-media rows
    and invalid unmarked video payloads are dropped."""
    video_details = {
        "text": "",
        "job": "vid_1",
        "job_id": "obs_1",
        "content_type": "video/mp4",
        "material": "video",
        "media_result": True,
        "signed_url": "https://secret.example/clip.mp4",
    }
    music_details = {
        "text": "",
        "material": "music",
        "media_result": True,
        "tracks": [{"id": "t1", "title": "Song"}],
    }
    empty_non_media = CustomMessage(
        id="jr-empty", custom_type=JOB_RESULT_MESSAGE_TYPE, details={"text": "   "}
    )
    malformed_video = CustomMessage(
        id="jr-bad-vid",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={"text": "Done", "job_id": "vid_2", "content_type": "video/mp4"},
    )
    null_material_video = CustomMessage(
        id="jr-null-mat",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={
            "text": "",
            "job": "vid_null",
            "job_id": "obs_null",
            "content_type": "video/mp4",
            "media_result": True,
            "material": None,
        },
    )
    null_material_video_with_text = CustomMessage(
        id="jr-null-mat-text",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={
            "text": "Clip note",
            "job": "vid_null2",
            "job_id": "obs_null2",
            "content_type": "video/mp4",
            "media_result": True,
            "material": None,
        },
    )
    video_msg = CustomMessage(
        id="jr-vid", custom_type=JOB_RESULT_MESSAGE_TYPE, details=video_details
    )
    music_msg = CustomMessage(
        id="jr-mus", custom_type=JOB_RESULT_MESSAGE_TYPE, details=music_details
    )

    replayed = fold_messages_to_entries(
        [
            empty_non_media,
            malformed_video,
            null_material_video,
            null_material_video_with_text,
            video_msg,
            music_msg,
        ]
    )
    assert [entry.id for entry in replayed] == ["jr-null-mat-text", "jr-vid", "jr-mus"]
    note, video, music = replayed
    assert note.details == {"media_result": True}
    assert video.text == ""
    assert video.details == {
        "media_result": True,
        "job": "vid_1",
        "job_id": "obs_1",
        "content_type": "video/mp4",
        "material": "video",
    }
    assert music.text == ""
    assert music.details == {"media_result": True, "material": "music"}

    # Live note_nonpeer_delivery matches replay: drops empty non-media, admits empty video/music.
    live = ProjectionFold(SessionProjection(session_id="sample", pid=1))
    live.note_nonpeer_delivery(
        "   ",
        message_id="jr-empty",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        display_details={"text": "   "},
    )
    live.note_nonpeer_delivery(
        "",
        message_id="jr-null-mat",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        display_details=null_material_video.details,
    )
    live.note_nonpeer_delivery(
        "",
        message_id="jr-vid",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        display_details=video_details,
    )
    live.note_nonpeer_delivery(
        "",
        message_id="jr-mus",
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        display_details=music_details,
    )
    assert [entry.id for entry in live.projection.transcript] == ["jr-vid", "jr-mus"]
    live_vid, live_mus = live.projection.transcript
    for key, val in video.details.items():
        assert live_vid.details[key] == val
    assert "signed_url" not in live_vid.details
    for key, val in music.details.items():
        assert live_mus.details[key] == val

    # Tier-3 frame pressure keeps bounded media receipt keys on job_result rows.
    proj = SessionProjection(
        session_id="sample",
        pid=1,
        transcript=[
            live_vid,
            live_mus,
            TranscriptEntry(id="big-tool", kind="tool", details={"output": "x" * 30_000}),
        ],
    )
    frame, degraded = cap_projection_frame(proj, cap_bytes=12_000)
    assert degraded
    assert frame["transcript"][0]["details"] == video.details
    assert frame["transcript"][1]["details"] == music.details
    assert frame["transcript"][2]["details"] == {}
