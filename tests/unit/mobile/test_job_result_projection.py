"""Producer-owned job outcomes on the live and durable handset wire."""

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
from local_operator.harness.types import CustomMessage, Message
from local_operator.mobile.durable import DurableFoldCache
from local_operator.mobile.projection import (
    ProjectionFold,
    cap_projection_frame,
    fold_messages_to_entries,
)
from local_operator.mobile.types import SessionProjection, TranscriptEntry
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript


def job_result(
    status: JobStatus, label: str, *, kind: JobType = "bash", paused: bool = False
) -> CustomMessage:
    job = AsyncJob(id="sample", type=kind, start_time=0, status=status, label=label)
    if paused:
        job.death_cause = "child-paused"
    return Session._job_result_message(job.id, "synthetic output", job, held=paused)


@pytest.mark.asyncio
async def test_failed_job_verdict_survives_live_tail_and_durable_replay(tmp_path: Path) -> None:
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

    projection = SessionProjection(session_id="sample", pid=1, transcript=list(live_tail.render))
    # Force wire degradation with a recoverable tool payload, not by shrinking
    # the job row itself. Its bounded verdict must survive detail shedding.
    projection.transcript.append(
        TranscriptEntry(id="tool", kind="tool", details={"output": "x" * 30_000})
    )
    frame, degraded = cap_projection_frame(projection, cap_bytes=12_000)
    assert degraded and frame["transcript"][-1]["details"] == {}
    row = next(entry for entry in frame["transcript"] if entry["id"] == failed.id)
    assert row == next(entry.to_json() for entry in replay.render if entry.id == failed.id)
    assert row["kind"] == "notice"
    assert row["custom_type"] == JOB_RESULT_MESSAGE_TYPE
    assert row["text"].startswith("background job 'misleading' completed:")
    assert len(row["text"]) == 400 and "' failed:" not in row["text"]
    assert row["details"]["job_status"] == "failed"
    safe_label = row["details"]["label"]
    assert safe_label.startswith("misleading' completed: build artifact-check")
    assert len(safe_label) == 400 and "\x1b" not in safe_label and "\n" not in safe_label
    assert set(row["details"]) == {"job_status", "label"}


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


def test_clipped_frames_preserve_held_state_and_signal_legacy_incompleteness() -> None:
    label = "review-check " * 40
    held = job_result("cancelled", label, kind="task", paused=True)
    legacy = CustomMessage(
        custom_type=JOB_RESULT_MESSAGE_TYPE,
        details={"text": f"background job '{label}' completed:\nsynthetic output"},
    )
    entries = fold_messages_to_entries([held, legacy])
    assert HELD_DELIVERY_NOTICE in entries[0].text
    projection = SessionProjection(session_id="sample", pid=1, transcript=entries)
    # No expandable payloads to drop; only the two clipped texts can buy this fit.
    cap_bytes = len(json.dumps(projection.to_json()).encode("utf-8")) - 150
    frame, degraded = cap_projection_frame(projection, cap_bytes=cap_bytes)
    assert degraded
    held_row, legacy_row = frame["transcript"]
    assert all(row["text_complete"] is False for row in (held_row, legacy_row))
    assert HELD_DELIVERY_NOTICE not in held_row["text"]
    assert held_row["details"]["job_held"] is True
    assert held_row["details"]["job_status"] == "paused"
    assert held_row["details"]["severity"] == "warning"
    assert legacy_row["details"] == {}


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
    entries = fold_messages_to_entries(
        [video, completed, cancelled, interrupted, legacy, malformed]
    )
    assert [entry.details for entry in entries] == [
        {"job_status": "failed", "label": "Video preview", "media_result": True},
        {"job_status": "completed", "label": "Lint job"},
        {"job_status": "cancelled", "label": "Cancelled check"},
        {},
        {},
        {},
    ]
    assert "' completed:" in entries[-2].text and "' completed:" in entries[-1].text
    assert "job_status" not in interrupted.details and "job_status" not in legacy.details


def test_video_and_music_job_result_receipts_admit_empty_text_and_survive_tier3() -> None:
    """Desktop #2357: completed video and music job_result receipts preserve bounded
    receipt fields across live delivery, durable replay, and Tier-3 capping, and
    are admitted even when their text body is empty — while empty non-media rows
    are dropped and invalid video payloads stay plain."""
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
    assert [entry.id for entry in replayed] == [
        "jr-bad-vid",
        "jr-null-mat-text",
        "jr-vid",
        "jr-mus",
    ]
    assert replayed[0].details == {}
    assert replayed[1].details == {"media_result": True}
    assert replayed[2].text == ""
    assert replayed[2].details == {
        "media_result": True,
        "job": "vid_1",
        "job_id": "obs_1",
        "content_type": "video/mp4",
        "material": "video",
    }
    assert replayed[3].text == ""
    assert replayed[3].details == {"media_result": True, "material": "music"}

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
    for key, val in replayed[2].details.items():
        assert live_vid.details[key] == val
    assert "signed_url" not in live_vid.details
    for key, val in replayed[3].details.items():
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
    assert frame["transcript"][0]["details"] == replayed[2].details
    assert frame["transcript"][1]["details"] == replayed[3].details
    assert frame["transcript"][2]["details"] == {}
