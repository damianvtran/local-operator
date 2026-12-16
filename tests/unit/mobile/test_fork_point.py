"""Fork-point evidence belongs to one durable user row, not a rendered window."""

from __future__ import annotations

import asyncio
import gc
import gzip
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import DocumentContent, ImageContent, Message
from local_operator.mobile import daemon
from local_operator.mobile.projection import ProjectionFold, bind_owner_fork_point
from local_operator.mobile.types import (
    PROJECTION_TRANSCRIPT_LIMIT,
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
    _projection_from_json,
)
from local_operator.resume import ORIGIN_NAME, write_session_title
from local_operator.session import compression, fork_point
from local_operator.session.side_conversations import SideSnapshot
from local_operator.session.transcript import Transcript

# Same deadlock backstop as tests/unit/harness/test_comms.py; the assertion
# is on the observed publication, never on its latency.
_DEADLOCK_GUARD_S = 30.0


def _marked(rows: list[dict[str, Any]]) -> list[str]:
    marked = [row for row in rows if "fork_point" in row]
    assert all(row["fork_point"] is True and row["kind"] == "user" for row in marked)
    return [row["id"] for row in marked]


def _cold(root: Path, sid: str) -> dict[str, Any]:
    projection = daemon._durable_projection(sid, root=root)
    assert projection is not None
    return daemon._projection_frame(projection)


def _page(root: Path, sid: str, **query: Any) -> list[dict[str, Any]]:
    page, more = daemon._history_page(
        sid, query.pop("before", None), query.pop("limit", 80), root=root, **query
    )
    return daemon._history_response(page, more, journal=query.get("journal", False))["entries"]


@pytest.mark.asyncio
async def test_cut_rename_reopen_and_fork_again(tmp_path: Path) -> None:
    parent = Transcript(tmp_path / "sessions" / "c0de00000001")
    first, cut, omitted = await parent.append_messages(
        [Message.user("same"), Message.assistant("answer"), Message.user("omit")]
    )
    original = parent.path.read_bytes()
    sid, _, _ = await parent.fork_snapshot(through_entry_id=cut.id)
    child = Transcript(parent.directory.parent / sid)
    assert not _marked(_cold(tmp_path, sid)["transcript"])
    write_session_title(child.directory, "Renamed", user_set=True, past_names=[])
    await child.append_custom("title", {"title": "Renamed"})
    own, reply, later = await child.append_messages(
        [Message.user("same"), Message.assistant("reply"), Message.user("same")]
    )
    pristine = child.path.read_bytes()
    rows = _page(tmp_path, sid)
    assert [row["id"] for row in rows] == [first.id, cut.id, own.id, reply.id, later.id]
    assert omitted.id not in {row["id"] for row in rows}
    assert _marked(rows) == [own.id] and rows[2]["text"] == "same"
    assert _cold(tmp_path, sid)["transcript"] == rows
    assert _marked(_page(tmp_path, sid, journal=True)) == [own.id]
    assert _marked(_page(tmp_path, sid, before=reply.id, limit=1)) == [own.id]
    assert _marked(_page(tmp_path, sid, after=cut.id, limit=1)) == [own.id]
    assert not _marked(_page(tmp_path, sid, after=own.id))
    assert not _marked(_page(tmp_path, sid, limit=1))
    nested, _, _ = await child.fork_snapshot()
    assert not _marked(_page(tmp_path, nested))
    newest = await Transcript(parent.directory.parent / nested).append_message(Message.user("same"))
    assert _marked(_cold(tmp_path, nested)["transcript"]) == [newest.id]
    assert _marked(_cold(tmp_path, sid)["transcript"]) == [own.id]
    assert not _marked(_page(tmp_path, parent.directory.name))
    assert child.path.read_bytes() == pristine and parent.path.read_bytes() == original


@pytest.mark.asyncio
async def test_pinned_tail_and_compaction_do_not_move_the_anchor(tmp_path: Path) -> None:
    parent = Transcript(tmp_path / "sessions" / "c0de00000002")
    first = await parent.append_message(Message.user("parent"))
    sid, _, _ = await parent.fork_snapshot()
    child = Transcript(parent.directory.parent / sid)
    own = await child.append_message(Message.user("fork"))
    tail = await child.append_messages(
        [Message.user(str(i)) for i in range(PROJECTION_TRANSCRIPT_LIMIT)]
    )
    frame = _cold(tmp_path, sid)
    assert frame["transcript_head_pinned"] and frame["transcript"][0]["id"] == first.id
    assert not _marked(frame["transcript"])
    assert _marked(_page(tmp_path, sid, before=tail[1].id, limit=2, journal=True)) == [own.id]
    await child.append_compaction(
        "summary", tail[-1].id, 500, preserved_user_turns=[{"id": own.id, "text": "fork"}]
    )
    assert not _marked(_cold(tmp_path, sid)["transcript"])
    assert _marked(_page(tmp_path, sid, before=tail[0].id)) == [own.id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "visible",
    [
        Message.user("Visible"),
        Message.user("", images=[ImageContent(data="aW1hZ2U=")]),
        Message.user(
            "",
            documents=[DocumentContent(data="aGk=", filename="note.txt", mime_type="text/plain")],
        ),
    ],
    ids=["text", "image-only", "document-only"],
)
async def test_blank_turn_does_not_consume_the_fork_point(tmp_path: Path, visible: Message) -> None:
    parent = Transcript(tmp_path / "sessions" / "c0de00000009")
    await parent.append_message(Message.user("inherited"))
    sid, _, _ = await parent.fork_snapshot()
    child = Transcript(parent.directory.parent / sid)
    await child.append_messages(
        [Message.user(""), Message.user("  "), visible, Message.user("later")]
    )
    assert fork_point.fork_point_id(child.directory) == visible.id
    assert _marked(_page(tmp_path, sid)) == [visible.id]


@pytest.mark.asyncio
async def test_side_fork_exact_seq_and_hidden_user_rows(tmp_path: Path) -> None:
    parent = Transcript(tmp_path / "sessions" / "c0de00000003")
    await parent.append_message(Message.user("inherited"))
    sid, _, _ = await parent.fork_snapshot(side=SideSnapshot(require_approval=False))
    child = Transcript(parent.directory.parent / sid)
    origin = child.directory / ORIGIN_NAME
    # The exact physical boundary outranks clock skew in both directions.
    origin.write_text(json.dumps({**json.loads(origin.read_text()), "forked_at": 1}))
    await child.append_messages(
        [
            Message.user("notice", provider_payload={"harness_injected": True}),
            Message.user("copy", provider_payload={"compaction_preserved": True}),
            Message.user(
                "hub",
                provider_payload={"hub_receipt": {"body": "delivery", "direction": "to_child"}},
            ),
        ]
    )
    assert fork_point.fork_point_id(child.directory) is None
    own = await child.append_message(Message.user("real"))
    assert fork_point.fork_point_id(child.directory) == own.id
    origin.write_text(json.dumps({**json.loads(origin.read_text()), "forked_at": own.ts + 1}))
    assert fork_point.fork_point_id(child.directory) == own.id


def test_boolean_is_not_a_journal_timestamp() -> None:
    payload = {"role": "user", "content": [{"text": "same"}]}
    row = {"type": "message", "id": "entry", "payload": payload}
    line = json.dumps({**row, "ts": True})
    assert fork_point._candidate(line, 1, 0, None) is None
    assert fork_point._candidate(line.encode(), 1, 0, None) is None
    assert fork_point._candidate(json.dumps({**row, "ts": 1}), 1, 0, None) == "entry"


def test_lookup_resumes_at_complete_lines_and_stops_after_first_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "sessions" / "c0de00000006"
    directory.mkdir(parents=True)
    (directory / ORIGIN_NAME).write_text('{"origin":"fork","forked_at":10}')
    journal = compression.plain_path(directory)
    body = {"type": "message", "payload": {"role": "user", "content": [{"text": "same"}]}}
    inherited = json.dumps({**body, "id": "old", "ts": 9}).encode()
    own = json.dumps({**body, "id": "new", "ts": 10}).encode()
    journal.write_bytes(inherited + b"\n" + own)
    visits: list[int] = []
    candidate = fork_point._candidate

    def observe(line: bytes | str, instant: float, seq: int, boundary: int | None) -> str | None:
        visits.append(seq)
        return candidate(line, instant, seq, boundary)

    monkeypatch.setattr(fork_point, "_candidate", observe)
    assert fork_point.fork_point_id(directory) is None
    assert fork_point.fork_point_id(directory) is None
    assert visits == [0]
    with journal.open("ab") as writer:
        writer.write(b"\n")
    assert fork_point.fork_point_id(directory) == "new"  # exact equality with the stamp
    with journal.open("ab") as writer:
        writer.write(b"{}\n")
    assert fork_point.fork_point_id(directory) == "new"
    assert visits == [0, 1]
    archive = directory / (journal.name + compression.ARCHIVE_SUFFIXES["gzip"])
    archive.write_bytes(gzip.compress(journal.read_bytes()))
    journal.unlink()
    assert fork_point.fork_point_id(directory) == "new"
    assert not journal.exists()  # reading must not restore an archive in place
    journal.write_bytes(inherited + b"\n")
    assert fork_point.fork_point_id(directory) is None


@pytest.mark.asyncio
async def test_local_dial_repair_is_not_applied_to_remote_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    parent = Transcript(tmp_path / "sessions" / "c0de00000004")
    await parent.append_message(Message.user("parent"))
    sid, _, _ = await parent.fork_snapshot()
    child = Transcript(parent.directory.parent / sid)
    own = await child.append_message(Message.user("own"))
    record = SessionRecord(1, "daemon", sid, "", "", "", 0, "")
    raw = _cold(tmp_path, sid)
    raw["transcript"][1].pop("fork_point")
    assert _marked(daemon._projection_from_json(raw, record).to_json()["transcript"]) == [own.id]
    assert not _marked(_projection_from_json(raw, record).to_json()["transcript"])
    # A peer can have the same ID with a different owner-local fork point.
    raw["transcript"][0]["fork_point"] = True
    assert _marked(_projection_from_json(raw, record).to_json()["transcript"]) == [
        raw["transcript"][0]["id"]
    ]
    (child.directory / ORIGIN_NAME).write_text('{"origin":"fork","forked_at":false}')
    assert not _marked(daemon._projection_from_json(raw, record).to_json()["transcript"])
    assert not _marked(_cold(tmp_path, sid)["transcript"])
    assert "fork_point" not in TranscriptEntry(id=own.id, kind="steer", fork_point=True).to_json()


@pytest.mark.parametrize("source_text", ["same question", "original question"])
def test_live_repeated_prompt_keeps_inherited_and_child_ids(source_text: str) -> None:
    # Another surface sends these prompts: Relay has no optimistic echo to
    # upgrade. Neither the inherited row nor a previous send is an echo.
    fold = ProjectionFold(SessionProjection(session_id="c0de00000010", pid=0))
    source = Message.user(source_text)
    answer = Message.assistant("answer in source")
    first, later = Message.user("same question"), Message.user("same question")
    fold.fold_history([source, answer])
    fold.set_fork_point(first.id)
    fold.absorb_user_event(first)
    rows = daemon._projection_frame(fold.projection)["transcript"]
    assert [row["id"] for row in rows] == [source.id, answer.id, first.id]
    assert _marked(rows) == [first.id]

    fold.absorb_user_event(later)
    rows = daemon._projection_frame(fold.projection)["transcript"]
    assert [row["id"] for row in rows] == [source.id, answer.id, first.id, later.id]
    assert _marked(rows) == [first.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_initial", [False, True])
async def test_live_correction_is_an_off_loop_upsert_on_the_committed_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_initial: bool
) -> None:
    parent = Transcript(tmp_path / "sessions" / "c0de00000005")
    old = Message.user("parent")
    await parent.append_message(old)
    sid, _, _ = await parent.fork_snapshot()
    child = Transcript(parent.directory.parent / sid)
    fold = ProjectionFold(SessionProjection(session_id=sid, pid=0))
    ready, checked = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    lookup = fork_point.fork_point_id
    workers: list[int] = []

    def observed(directory: Path) -> str | None:
        workers.append(threading.get_ident())
        result = lookup(directory)
        if len(workers) == 1:
            loop.call_soon_threadsafe(checked.set)
            assert release.wait(_DEADLOCK_GUARD_S)
            if fail_initial:
                raise RuntimeError("first lookup failed")
        return result

    monkeypatch.setattr(fork_point, "fork_point_id", observed)
    detach = bind_owner_fork_point(fold, SimpleNamespace(transcript=child), ready.set)
    try:
        fold.fold_history([old])
        await asyncio.wait_for(checked.wait(), _DEADLOCK_GUARD_S)
        prompt = Message.user("first on fork")
        fold.note_user_message(prompt.text, message_id=prompt.id)
        before = daemon._projection_frame(fold.projection)
        assert not _marked(before["transcript"])
        # Both commits overtake the initial empty read. Coalesce them into
        # one retry, even if that first read failed instead of returning None.
        await child.append_message(prompt)
        later = Message.user(prompt.text)
        await child.append_message(later)
        assert len(workers) == 1
        release.set()
        await asyncio.wait_for(ready.wait(), _DEADLOCK_GUARD_S)
        assert len(workers) == 2 and owner not in workers
        after = daemon._projection_frame(fold.projection)
        assert _marked(after["transcript"]) == [prompt.id]
        event = daemon._projection_delta_or_live_event(before, after, have="", delta=True)
        assert event.startswith("event: projection_delta\n")
        delta = json.loads(event.split("data: ")[1])
        assert delta["transcript_ops"] == [{"op": "upsert", "row": after["transcript"][-1]}]
        fold.fold_history([old, prompt, later])
        assert _marked(fold.projection.to_json()["transcript"]) == [prompt.id]
    finally:
        release.set()
        detach()


def test_stalled_owner_lookup_can_detach_without_another_loop_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = Transcript(tmp_path / "sessions" / "c0de00000011")
    fold = ProjectionFold(SessionProjection(session_id=transcript.directory.name, pid=0))
    loop = asyncio.new_event_loop()
    errors: list[str] = []
    loop.set_exception_handler(lambda _, context: errors.append(context["message"]))
    started, release = asyncio.Event(), threading.Event()
    notified = threading.Event()

    def stalled(directory: Path) -> str:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(_DEADLOCK_GUARD_S)
        return "late"

    monkeypatch.setattr(fork_point, "fork_point_id", stalled)

    async def bind() -> Callable[[], None]:
        detach = bind_owner_fork_point(fold, SimpleNamespace(transcript=transcript), notified.set)
        await asyncio.wait_for(started.wait(), _DEADLOCK_GUARD_S)
        return detach

    # Synchronous host teardown cannot pump the stopped loop to deliver a
    # queued Task.cancel(). Join the worker before forcing the destructor.
    with ThreadPoolExecutor(max_workers=1) as executor:
        loop.set_default_executor(executor)
        try:
            detach = loop.run_until_complete(bind())
            detach()
            del detach
        finally:
            loop.close()
            release.set()
        pending = [repr(task) for task in asyncio.all_tasks(loop)]
    gc.collect()
    assert not errors and not pending, (errors, pending)
    assert not notified.is_set() and fold.fork_point_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["session_id", "transcript", "detach", "other_thread"])
async def test_late_owner_lookup_cannot_decorate_a_rebound_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    transcript = Transcript(tmp_path / "sessions" / "c0de00000007")
    projection = SessionProjection(session_id=transcript.directory.name, pid=0)
    fold = ProjectionFold(projection)
    session = SimpleNamespace(transcript=transcript)
    notified, settled = asyncio.Event(), asyncio.Event()
    # Queue the result but don't yield to its callback until the host has
    # reused the projection object (even the row ID can be the same).
    loop = asyncio.get_running_loop()
    lookup: asyncio.Future[str | None] = loop.create_future()
    monkeypatch.setattr(loop, "run_in_executor", lambda *args: lookup)
    detach = bind_owner_fork_point(fold, session, notified.set)
    try:
        lookup.add_done_callback(lambda _: settled.set())
        lookup.set_result("shared-id")
        if change == "session_id":
            projection.session_id = "c0de00000008"
        elif change == "transcript":
            session.transcript = Transcript(transcript.directory)
        elif change == "other_thread":
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(detach).result(timeout=_DEADLOCK_GUARD_S)
        else:
            detach()
        projection.transcript = [TranscriptEntry(id="shared-id", kind="user")]
        await asyncio.wait_for(settled.wait(), _DEADLOCK_GUARD_S)
        assert not notified.is_set() and fold.fork_point_id is None
        assert not _marked(projection.to_json()["transcript"])
    finally:
        detach()
