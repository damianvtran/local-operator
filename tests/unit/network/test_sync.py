"""The sync primitive: the copy set, the incremental cursor, and the replica.

NO RELAYS HERE, on purpose. ``network/sync.py`` takes its transport as a callable
(``ask``), so the whole copy path — plan, chunked fetch, verification, resumption,
the cursor — is exercised against a second config root directly. What that buys is
that these are UNIT tests of the protocol's byte-level promises: an append that is
only the append region, a compaction that forces a full replace, a torn chunk that
is refused, a resume that is verified rather than hopeful. The relay's own use of
this code is tested in ``test_mobility.py``, which is where the link is real.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import sync
from local_operator.session import checklist, compression


def _ask(root: Path) -> Any:
    """A transport that serves ``root`` in-process — the owner's half, no link."""

    def ask(frame: dict[str, Any]) -> dict[str, Any]:
        phase = str(frame.get("phase") or "")
        session_id = str(frame.get("session_id") or "")
        if phase == "plan":
            return sync.build_manifest(
                root, session_id, have=frame.get("have") if isinstance(frame, dict) else {}
            )
        if phase == "fetch":
            return sync.serve_fetch(
                root,
                session_id,
                plan=str(frame.get("plan_id") or ""),
                name=str(frame.get("name") or ""),
                offset=int(frame.get("offset") or 0),
                limit=int(frame.get("limit") or sync.SYNC_CHUNK_BYTES),
            )
        if phase == "verify":
            return sync.serve_verify(
                root,
                session_id,
                plan=str(frame.get("plan_id") or ""),
                name=str(frame.get("name") or ""),
                prefix_bytes=int(frame.get("prefix_bytes") or 0),
                prefix_digest=str(frame.get("prefix_digest") or ""),
            )
        raise AssertionError(f"unexpected phase {phase!r}")

    return ask


def _row(index: int, text: str) -> str:
    return json.dumps({"id": f"e{index}", "type": "user", "content": text}) + "\n"


def seed(root: Path, session_id: str, *, rows: int = 3) -> Path:
    """One session with the WHOLE copy set, so a test can assert it all travels."""
    from local_operator.asks.store import ASKS_LOG_NAME
    from local_operator.fork import (
        BOOT_PROMPT_NAME,
        FORK_BOUNDARY_NAME,
        FORK_BOUNDARY_VERSION,
    )
    from local_operator.resume import (
        ATTACHMENT_SIDECAR_NAME,
        GOAL_SIDECAR_NAME,
        ORIGIN_NAME,
        TITLE_SIDECAR_NAME,
    )
    from local_operator.session.channel_spend import (
        PENDING_OWNER_APPEND,
        PENDING_SIDECAR_NAME,
    )
    from local_operator.session.retention import DESKTOP_MARKER_NAME
    from local_operator.session.runtime.inbox import INBOX_NAME
    from local_operator.session.runtime.journal import EXIT_RECORD_NAME
    from local_operator.session.runtime.registry import (
        SIGNAL_RECEIPT_NAME,
        SIGNAL_REFUSALS_NAME,
        STOP_MARKER_NAME,
        TURN_JOURNAL_NAME,
    )
    from local_operator.tools.eval import KERNEL_MARKER_NAME

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(
        "".join(_row(index, f"line {index}") for index in range(rows)), encoding="utf-8"
    )
    # A saved check and its revision live outside the transcript; copying only
    # the journal would silently reset the task on the destination.
    item = checklist.Item(source="21f83b56", checked=True, revision=1)
    state = checklist.State(revision=1, items={"answer": {"0": item}})
    (directory / checklist._FILE).write_text(state.model_dump_json(), encoding="utf-8")
    (directory / TITLE_SIDECAR_NAME).write_text(
        json.dumps({"title": "mesh design"}), encoding="utf-8"
    )
    (directory / ATTACHMENT_SIDECAR_NAME).write_text(
        json.dumps({"team": "lopdev"}), encoding="utf-8"
    )
    (directory / ORIGIN_NAME).write_text(json.dumps({"origin": "fork"}), encoding="utf-8")
    # The durable cwd record travels (``sync.COPY_SET_NAMES``) and the round trip
    # asserts every member arrives, so the fixture holds one.
    (directory / "cwd.json").write_text(
        json.dumps({"v": 1, "cwd": "/home/u/proj", "at": 1.0, "source": "birth"}),
        encoding="utf-8",
    )
    (directory / "team-suggestions-latch.json").write_text(
        json.dumps({"ever_attached": True, "declined": True}), encoding="utf-8"
    )
    (directory / TURN_JOURNAL_NAME).write_text(json.dumps({"turn": 2}), encoding="utf-8")
    (directory / STOP_MARKER_NAME).write_text(json.dumps({"rung": "sigterm"}), encoding="utf-8")
    # The runtime's signal receipt travels with the same reasoning as the marker
    # beside it, and the round trip below asserts EVERY ``COPY_SET_NAMES`` member
    # arrives, so the fixture has to hold one.
    (directory / SIGNAL_RECEIPT_NAME).write_text(
        json.dumps({"v": 1, "kind": "runtime", "signals": [{"name": "SIGTERM"}]}),
        encoding="utf-8",
    )
    # The refusals record (a terminating signal the runtime declined) is the
    # receipt's sibling and travels for the same reason; the round trip asserts
    # EVERY ``COPY_SET_NAMES`` member arrives, so the fixture holds one.
    (directory / SIGNAL_REFUSALS_NAME).write_text(
        json.dumps({"v": 1, "kind": "runtime", "refusals": [{"name": "SIGTERM"}]}),
        encoding="utf-8",
    )
    # The runtime's exit record travels for the reason the receipt beside it
    # does, and the round trip below asserts EVERY ``COPY_SET_NAMES`` member
    # arrives, so the fixture holds one.
    (directory / EXIT_RECORD_NAME).write_text(
        json.dumps(
            {
                "v": 1,
                "kind": "runtime-exit",
                "session_id": session_id,
                "pid": 4242,
                "started_at": 1_700_000_000.0,
                "at": 1_700_000_100.0,
                "reason": "idle-exit",
                "detail": "",
                "requested": False,
                "build": "",
                "pressure": {"free_disk_bytes": None, "load_1m": None},
            }
        ),
        encoding="utf-8",
    )
    (directory / INBOX_NAME).write_text(json.dumps({"id": "m1"}) + "\n", encoding="utf-8")
    # THE ASK QUEUE'S LOG (``asks/store.ASKS_LOG_NAME``): an ask still open when a
    # session is copied has to travel with it, or the destination reads as a
    # session nobody asked anything and refuses the answer already given. Same
    # class as ``inbox.jsonl`` above — an append-only log the session owns — and
    # in the fixture for the reason the KERNEL marker is: the round trip below
    # asserts every COPY_SET_NAMES member arrives.
    (directory / ASKS_LOG_NAME).write_text(
        json.dumps(
            {
                "v": 1,
                "kind": "queued",
                "ask_id": "a-1234",
                "at": 1_700_000_000_000,
                "expires_at": 1_700_003_600_000,
                "timeout_s": 3600,
                "urgent": False,
                "tool_call_id": "call-1",
                "questions": [
                    {
                        "id": "q0",
                        "question": "deploy or roll back?",
                        "options": [],
                        "multi": False,
                        "secret": False,
                        "persist": False,
                        "recommended": None,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / FORK_BOUNDARY_NAME).write_text(
        json.dumps({"version": FORK_BOUNDARY_VERSION}), encoding="utf-8"
    )
    (directory / DESKTOP_MARKER_NAME).write_text(json.dumps({"cwd": "/tmp"}), encoding="utf-8")
    # The eval kernel's restart marker: it TRAVELS with the session so a copy's
    # first cell still gets the restart notice instead of silently fresh state
    # (0b20e09d5 put it in the copy set). The round trip below asserts every
    # COPY_SET_NAMES member arrives, so the fixture has to give the session one
    # of each — this included — or the assertion is testing the fixture.
    (directory / KERNEL_MARKER_NAME).write_text(
        json.dumps({"generation": "seed-000000000000", "written_at_ms": 1}), encoding="utf-8"
    )
    # THE TWO THE FOLD AND THE FORK ADDED, in the fixture for the same reason the two
    # below are: a test that asserts "every name in COPY_SET_NAMES arrives" has to give the
    # session one of each, or it is testing the fixture. A judged goal (``resume``) and a
    # fork's unconsumed opening message (``fork``) are both content (review round 2,
    # MAJOR 1).
    (directory / GOAL_SIDECAR_NAME).write_text(
        json.dumps({"goal": "ship the move", "status": "active"}), encoding="utf-8"
    )
    (directory / BOOT_PROMPT_NAME).write_text(
        json.dumps({"version": 1, "text": "start here"}), encoding="utf-8"
    )
    # The portable memory export: one of each, or the round trip tests the fixture.
    (directory / "memory-session.jsonl").write_text(
        json.dumps({"v": 1, "placeholder": "opaque bytes; the copy never parses it"}) + "\n",
        encoding="utf-8",
    )
    # THE PENDING-VOICE MARKERS, one line in the exact shape
    # ``channel_spend.write_pending_record`` emits — in the fixture for the same
    # reason every entry type is (the round trip below asserts each
    # ``COPY_SET_NAMES`` member arrives, so a missing one would be testing the
    # fixture), and written from the owner's own constants so a rename cannot
    # leave a stale literal here.
    (directory / PENDING_SIDECAR_NAME).write_text(
        json.dumps(
            {
                "record_id": "tts:seed-1",
                "channel": "tts",
                "ts_ms": 1,
                "reason": PENDING_OWNER_APPEND,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    # THE BIRTH TIME and a SCRATCHPAD with a file in it: the two entries whose
    # absence from the copy set let a move delete them for good (review round 1,
    # B-M2). In the fixture because every copy test should see them.
    # Harness-import provenance travels with an imported conversation. Seeded
    # here because the round trip below asserts every COPY_SET_NAMES member
    # arrives; a native session without it is valid and the copier filters
    # absent names.
    (directory / "harness-import.json").write_text(
        json.dumps(
            {
                "v": 1,
                "source": "synthetic",
                "source_id": "seed",
                "status": "complete",
                "capture_memory": False,
            }
        ),
        encoding="utf-8",
    )
    # THE TEMPORARY-CHAT MARK (``session/temporary.MARK_NAME``), in the KEPT
    # shape ``write_mark`` lands: a moved chat that arrived unmarked would be
    # retained silently on its new device. One of each, or the round trip below
    # tests the fixture.
    from local_operator.session.temporary import MARK_NAME, MARK_VERSION

    (directory / MARK_NAME).write_text(
        json.dumps(
            {
                "v": MARK_VERSION,
                "temporary": False,
                "session_id": session_id,
                "kept_at": 1_700_000_000.0,
                "by": "cli",
            }
        ),
        encoding="utf-8",
    )
    (directory / "created_at.json").write_text("1758230400.5", encoding="utf-8")
    (directory / "scratchpad").mkdir(exist_ok=True)
    (directory / "scratchpad" / "notes.md").write_text("the operator's notes", encoding="utf-8")
    (directory / "scratchpad" / "logs").mkdir(exist_ok=True)
    (directory / "scratchpad" / "logs" / "run.txt").write_text("nested", encoding="utf-8")
    # A file that must NEVER travel: the liveness marker names a pid.
    (directory / ".session.pid").write_text("4242", encoding="utf-8")
    (directory / "subagent-roster.v1.json").write_text("[]", encoding="utf-8")
    # An attachment the transcript references, in the shared content-addressed store.
    blob = b"\x89PNG-ish bytes nobody can decode"
    ref = "0" * 32
    (root / "attachments").mkdir(parents=True, exist_ok=True)
    (root / "attachments" / f"{ref}.bin").write_bytes(blob)
    (root / "attachments" / f"{ref}.json").write_text(
        json.dumps({"mime_type": "image/png"}), encoding="utf-8"
    )
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"id": "e9", "type": "image", "attachment": ref, "mime_type": "image/png"})
            + "\n"
        )
    return directory


# ---------------------------------------------------------------------------
# The copy set
# ---------------------------------------------------------------------------


def test_the_copy_set_names_match_the_modules_that_own_them() -> None:
    """The literals in ``sync.COPY_SET_NAMES`` are pinned against their owners.

    The list is spelled there rather than imported because the relay imports this
    module at CONSTRUCTION and those are session-engine modules. A duplicated
    literal is only safe with a test that fails when the two come apart — which is
    this one, and it is the reason the duplication is allowed.

    IT IS AN ALLOW-LIST OF WHOLE ENTRY TYPES, so the two lists together have to
    cover everything the product can put in a session directory; the enumeration
    half of that is ``test_sync_copy_set.py``, which imports the entry names from
    the modules that create them.
    """
    from local_operator.asks.store import ASKS_LOG_NAME
    from local_operator.fork import BOOT_PROMPT_NAME, FORK_BOUNDARY_NAME
    from local_operator.memory import SESSION_EXPORT_NAME
    from local_operator.resume import (
        ATTACHMENT_SIDECAR_NAME,
        GOAL_SIDECAR_NAME,
        ORIGIN_NAME,
        TITLE_SIDECAR_NAME,
    )
    from local_operator.session.channel_spend import PENDING_SIDECAR_NAME
    from local_operator.session.compression import ARCHIVE_FILENAMES
    from local_operator.session.creation import CREATED_AT_NAME, CWD_RECORD_NAME
    from local_operator.session.retention import DESKTOP_MARKER_NAME
    from local_operator.session.runtime.inbox import INBOX_NAME
    from local_operator.session.runtime.journal import EXIT_RECORD_NAME
    from local_operator.session.runtime.registry import (
        SIGNAL_RECEIPT_NAME,
        SIGNAL_REFUSALS_NAME,
        STOP_MARKER_NAME,
        TURN_JOURNAL_NAME,
    )
    from local_operator.session.temporary import MARK_NAME as TEMPORARY_MARK_NAME
    from local_operator.tools.eval import KERNEL_MARKER_NAME

    assert set(sync.COPY_SET_NAMES) == {
        "transcript.jsonl",
        # THE TRANSCRIPT'S OTHER SPELLINGS: a compressed session's body is one of
        # these names INSTEAD OF ``transcript.jsonl``, and both have to be accounted
        # for because ``assert_complete`` asks before anything restores it (M-1/Q-3:
        # unlisted, the archive refused the move of every session past
        # ``after_days``). They never travel under these names — the prepare
        # restores the plain journal first — so this pin is about accounting.
        *ARCHIVE_FILENAMES,
        checklist._FILE,
        TITLE_SIDECAR_NAME,
        ATTACHMENT_SIDECAR_NAME,
        ORIGIN_NAME,
        TURN_JOURNAL_NAME,
        STOP_MARKER_NAME,
        # The target-side twin of the marker above: a runtime's own receipt of a
        # termination signal it received. Evidence ABOUT a run, keyed to that run's
        # pid, so it travels with the session exactly as the marker does.
        SIGNAL_RECEIPT_NAME,
        # The receipt's sibling: terminating signals the runtime REFUSED. Unlisted,
        # a session that refused one signal could no longer be moved
        # (``assert_complete`` -> ``unlisted_content``).
        SIGNAL_REFUSALS_NAME,
        # The runtime's durable exit record: when and why the last run left. A
        # move that dropped it would leave the destination reading "no record
        # attests to a stop" — the SIGKILL shape — silently rewriting the
        # session's history (review round 1).
        EXIT_RECORD_NAME,
        INBOX_NAME,
        ASKS_LOG_NAME,
        FORK_BOUNDARY_NAME,
        DESKTOP_MARKER_NAME,
        # The session's birth time: without it a moved conversation reads as
        # newly created on the destination (``session_created_at`` falls back to
        # ``st_birthtime``) and the real date is gone with the source (B-M2).
        CREATED_AT_NAME,
        # The durable cwd record: an idle exec/TUI session's only cwd, so a later move
        # from the destination still finds its worktree (remapped at the promote).
        CWD_RECORD_NAME,
        # The judged-goal record (review round 2, MAJOR 1) and a fork's unconsumed
        # opening message: both are a session's own content, and both landed in neither
        # list while this branch was open.
        GOAL_SIDECAR_NAME,
        BOOT_PROMPT_NAME,
        # The eval kernel's restart marker: a fact about the SESSION, not a
        # liveness claim about the source process, so it travels — the
        # destination of a move has no kernel from the source, and this file is
        # how its first cell still learns the namespace was left behind
        # (0b20e09d5; the why is spelled out at ``sync.COPY_SET_NAMES``).
        KERNEL_MARKER_NAME,
        # The pending-voice markers (``session.channel_spend``): a session that is
        # forked or moved while a charge is still unfoled must arrive with the fact
        # stated, or the destination reads as a conversation whose voice spend never
        # existed while the record sits unjoined in analytics — same class as
        # ``asks.jsonl`` and ``goal.json`` above (the argument is at
        # ``sync.COPY_SET_NAMES``).
        PENDING_SIDECAR_NAME,
        # The session-scope slice of the memory store (memory.SESSION_EXPORT_NAME): a
        # move must carry it even when mesh memory replication is off, or the moved
        # session loses every fact it stored (sync.COPY_SET_NAMES has the argument).
        SESSION_EXPORT_NAME,
        # Harness-import provenance/idempotency and the capture-memory opt-out:
        # losing it would re-enable auto-capture on a moved imported session and
        # make the next import look native (sync.COPY_SET_NAMES has the argument).
        "harness-import.json",
        # The temporary-chat mark: a moved temporary chat must still be deleted on
        # its new device, not silently retained there (sync.COPY_SET_NAMES).
        TEMPORARY_MARK_NAME,
        "team-suggestions-latch.json",
    }
    # And the deny-list is a real deny-list: every name on it is a file a session
    # directory actually holds, so the copy's allow-list is the only thing keeping
    # them out — and every one of them states WHY, because the next name added here
    # is a decision somebody has to be able to review (see
    # ``test_sync_copy_set.py`` for the enumeration that makes the decision
    # unavoidable).
    assert ".session.pid" in sync.NEVER_COPIED
    assert "subagent-roster.v1.json" in sync.NEVER_COPIED
    assert set(sync.EXCLUDED_ENTRIES) == set(sync.NEVER_COPIED)
    assert all(reason.strip() for reason in sync.EXCLUDED_ENTRIES.values())
    assert not (set(sync.NEVER_COPIED) & set(sync.COPY_SET_NAMES))
    assert not (set(sync.NEVER_COPIED) & set(sync.COPY_SET_TREES))


# ---------------------------------------------------------------------------
# The copy
# ---------------------------------------------------------------------------


def test_team_suggestion_latch_sidecar_travels_with_copy_plan_and_lands_at_dest(
    tmp_path: Path,
) -> None:
    from local_operator.resume import (
        TEAM_SUGGESTION_LATCH_SIDECAR_NAME,
        read_team_suggestion_latches,
    )

    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "9f3ac1e0b7d2")
    payload = {"ever_attached": True, "declined": True}
    raw = json.dumps(payload).encode("utf-8")
    (directory / TEAM_SUGGESTION_LATCH_SIDECAR_NAME).write_bytes(raw)
    dest = tmp_path / "holder"

    # Assert the owner's copy plan (build_manifest) explicitly lists the latch sidecar.
    manifest = sync.build_manifest(source, "9f3ac1e0b7d2")
    listed = json.dumps(manifest)
    assert TEAM_SUGGESTION_LATCH_SIDECAR_NAME in listed

    result = sync.sync_from(source, "9f3ac1e0b7d2", ask=_ask(source), into=dest)
    assert result["ok"] is True, result
    assert (dest / TEAM_SUGGESTION_LATCH_SIDECAR_NAME).read_bytes() == raw
    assert read_team_suggestion_latches(dest) == (True, True)


def test_a_copy_transfers_the_whole_set_byte_for_byte_and_verifies_it(tmp_path: Path) -> None:
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "9f3ac1e0b7d2")
    saved_checks = (directory / checklist._FILE).read_bytes()
    dest = tmp_path / "holder"

    result = sync.sync_from(source, "9f3ac1e0b7d2", ask=_ask(source), into=dest)

    assert result["ok"] is True
    assert result["mode"] == "replace"
    assert result["bytes"] > 0
    transcript = (directory / "transcript.jsonl").read_bytes()
    assert (dest / "transcript.jsonl").read_bytes() == transcript
    assert (dest / checklist._FILE).read_bytes() == saved_checks
    for name in sync.COPY_SET_NAMES:
        # The transcript travels under ONE of its names: this fixture is plain, so the
        # archive forms are the spellings it does not have.
        if name == "transcript.jsonl" or name in compression.ARCHIVE_FILENAMES:
            continue
        assert (dest / name).is_file(), name
    # THE SCRATCHPAD TREE TRAVELS, per file, byte for byte — including a nested
    # directory. This is the half of B-M2 that was destroyed outright: the tree was
    # not in the copy set and the commit deleted the source.
    assert (dest / "scratchpad" / "notes.md").read_text(encoding="utf-8") == (
        "the operator's notes"
    )
    assert (dest / "scratchpad" / "logs" / "run.txt").read_text(encoding="utf-8") == "nested"
    assert result["items"] >= 2, "the tree's files are items like any other"
    # THE FILES THAT MUST NOT TRAVEL. A copied `.session.pid` would name the
    # SOURCE's process as the owner of the destination's copy, which is how a
    # viewer refuses to open a session that is not running there.
    assert not (dest / ".session.pid").exists()
    assert not (dest / "subagent-roster.v1.json").exists()
    # The referenced blob came with it, into the replica's own store — AND ITS
    # SIDECAR, without which the store cannot resolve the mime type and an image
    # downloads as the wrong type (review round 1, M-1).
    assert (dest / "attachments" / f"{'0' * 32}.bin").is_file()
    assert (dest / "attachments" / f"{'0' * 32}.json").is_file()
    assert result["attachments"] == 2, "the blob and its sidecar are both items"


def test_the_cursor_records_the_verified_prefix_not_a_hopeful_offset(tmp_path: Path) -> None:
    source = tmp_path / "owner"
    source.mkdir()
    seed(source, "abc123")
    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)

    cursor = sync.read_replica_cursor(source, "abc123")["cursor"]
    payload = (source / "sessions" / "abc123" / "transcript.jsonl").read_bytes()
    assert cursor["prefix_bytes"] == len(payload)
    assert cursor["prefix_digest"] == sync.sha256_bytes(payload)
    assert cursor["frontier"]


def test_the_second_sync_sends_only_the_append_region(tmp_path: Path) -> None:
    """R22's whole point: a follow-up sync costs the delta, not the transcript."""
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    before = (directory / "transcript.jsonl").stat().st_size

    appended = _row(42, "the turn that just finished") + _row(43, "and its answer")
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(appended)

    plan = sync.build_manifest(
        source, "abc123", have={"cursor": sync.read_replica_cursor(source, "abc123")["cursor"]}
    )
    assert plan["transcript"]["mode"] == "append"
    assert plan["transcript"]["region_bytes"] == len(appended.encode())

    second = sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert second["mode"] == "append"
    # ONLY the append region crossed: the delta is the new rows' bytes, and the
    # destination's file is the source's file.
    assert second["bytes"] == len(appended.encode())
    assert (dest / "transcript.jsonl").read_bytes() == (directory / "transcript.jsonl").read_bytes()
    assert (directory / "transcript.jsonl").stat().st_size == before + len(appended.encode())


def test_a_compaction_forces_a_full_replace(tmp_path: Path) -> None:
    """``Transcript.compact_file`` rewrites the file, so the prefix digest moves.

    This is what makes the cursor safe to keep: an append is offered ONLY when the
    owner's own first ``prefix_bytes`` still hash to what the holder recorded, and a
    compaction is exactly the operation that breaks that.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    cursor = sync.read_replica_cursor(source, "abc123")["cursor"]

    # A compaction: same rows, one of them rewritten (the prune journal folded in),
    # replacing the file exactly as ``compact_file`` does.
    payload = (directory / "transcript.jsonl").read_bytes()
    compacted = payload.replace(b"line 1", b"line one")
    (directory / "transcript.jsonl").write_bytes(compacted)

    plan = sync.build_manifest(source, "abc123", have={"cursor": cursor})
    assert plan["transcript"]["mode"] == "replace"
    assert plan["transcript"]["region_bytes"] == len(compacted)

    second = sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert second["mode"] == "replace"
    assert (dest / "transcript.jsonl").read_bytes() == compacted


def test_a_torn_tail_row_is_not_served(tmp_path: Path) -> None:
    """A half-written last line is dropped; the next sync carries it whole.

    ``--keep`` copies a session that is still being written, so the boundary both
    sides can agree on without parsing is the last newline.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    complete = (directory / "transcript.jsonl").read_bytes()
    torn = b'{"id": "e77", "type": "assist'
    with (directory / "transcript.jsonl").open("ab") as handle:
        handle.write(torn)

    plan = sync.build_manifest(source, "abc123")
    assert plan["transcript"]["total_bytes"] == len(complete)
    assert plan["transcript"]["source_bytes"] == len(complete) + len(torn)
    # And once the runtime finishes the row, the next plan carries it.
    with (directory / "transcript.jsonl").open("ab") as handle:
        handle.write(b'ant", "content": "done"}\n')
    grown = sync.build_manifest(source, "abc123")
    assert grown["transcript"]["total_bytes"] > len(complete)


def test_a_session_with_no_transcript_yet_is_refused_as_a_wait(tmp_path: Path) -> None:
    """QA delta, Q-D4: the ordinary case is a WAIT, not an internal fault.

    A conversation created a moment ago has its directory here and no transcript until
    its runtime finishes starting up — measured on two real devices: the file appears
    about 10 s later and the identical move then succeeds, so the first recall of a
    fresh session is a race with a warm-up and not a dead end. The refusal used to BE
    the ``OSError`` — "... has no transcript to sync on this device ([Errno 2] No such
    file or directory: '.../transcript.jsonl')" — which reads as a broken install and
    sends the reader to a path instead of to the retry that resolves it.
    """
    source = tmp_path / "owner"
    (source / "sessions" / "abc123").mkdir(parents=True)

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.build_manifest(source, "abc123")

    assert refusal.value.code == "no_session"
    sentence = refusal.value.message
    assert "has no transcript on this device yet" in sentence
    assert "try again in a few seconds" in sentence
    # THE ERRNO IS NOT THE RECEIPT: no path, no errno number, nothing a reader has to
    # translate into a fact about their conversation.
    assert "Errno" not in sentence and "transcript.jsonl" not in sentence


def test_a_session_this_device_does_not_hold_reads_differently_from_a_cold_one(
    tmp_path: Path,
) -> None:
    """The same ``no_session`` code, a different fact — nothing here at all.

    Kept apart from the warm-up case above because the retry advice is only true for
    one of them: a session this device does not hold will not appear in a few seconds.
    """
    source = tmp_path / "owner"
    source.mkdir()

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.build_manifest(source, "abc123")

    assert refusal.value.code == "no_session"
    assert "this device does not hold abc123" in refusal.value.message


def test_a_transcript_that_is_not_a_file_is_not_reported_as_a_wait(tmp_path: Path) -> None:
    """Aida round 2, finding 2: only a MISSING transcript is a wait.

    The enclosing ``except OSError`` catches every errno, not only ``ENOENT``, so the wait
    sentence is gated on it: a ``transcript.jsonl`` that is a directory (``EISDIR``) never
    resolves by trying again in a few seconds, and printing the warm-up advice for it both
    lies and throws away the one fact the old sentence carried. The session directory is
    present here, which is exactly the distinction the first version of this sentence got
    wrong.
    """
    source = tmp_path / "owner"
    (source / "sessions" / "abc123" / "transcript.jsonl").mkdir(parents=True)

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.build_manifest(source, "abc123")

    assert refusal.value.code == "no_session"
    assert "could not be read" in refusal.value.message
    assert "try again in a few seconds" not in refusal.value.message


def test_an_unreadable_transcript_is_not_reported_as_a_wait(tmp_path: Path) -> None:
    """The same gate for ``EACCES``: a permission problem is not a warm-up either."""
    if os.geteuid() == 0:  # pragma: no cover - root ignores the mode bits
        pytest.skip("running as root: mode bits do not deny a read")
    source = tmp_path / "owner"
    directory = source / "sessions" / "abc123"
    directory.mkdir(parents=True)
    transcript = directory / "transcript.jsonl"
    transcript.write_text(_row(1, "a turn"), encoding="utf-8")
    transcript.chmod(0)

    try:
        with pytest.raises(sync.SyncRefused) as refusal:
            sync.build_manifest(source, "abc123")
    finally:
        transcript.chmod(0o600)

    assert refusal.value.code == "no_session"
    assert "could not be read" in refusal.value.message
    assert "try again in a few seconds" not in refusal.value.message


def test_an_interrupted_copy_never_leaves_a_partial_file_behind(tmp_path: Path) -> None:
    """THE COST OF STAGING, STATED: a cut-off copy is not reused, and no partial file shows.

    The interrupted attempt is modelled the way a dropped link models it: the
    transport stops answering mid-file, with a transcript big enough to need several
    chunks. Under the old in-place write the destination was left holding a PARTIAL
    transcript — the file a reader opens, and the file the reviewer's probe watched
    a recovery promote as a session ending mid-row. The attempt is now staged and
    replaced atomically, so what the destination holds afterwards is either nothing
    or the previous COMPLETE copy, never a prefix presented as the conversation.

    WHAT IT COSTS, said plainly because it is a real trade: the interrupted file is
    re-sent from its start on the next attempt, where the old design could reuse the
    partial bytes. The resumption the design actually depends on is the APPEND one
    and it is untouched — an adopted copy plus a longer source transfers only the
    delta, from a prefix the OWNER verified
    (``test_the_second_sync_sends_only_the_append_region`` and
    ``test_a_resume_never_takes_the_destination_s_word_for_it``).
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        for index in range(200, 2600):
            handle.write(_row(index, "x" * 400))
    dest = tmp_path / "holder"
    real = _ask(source)
    delivered = {"chunks": 0}

    def flaky(frame: dict[str, Any]) -> dict[str, Any]:
        if frame.get("phase") == "fetch":
            delivered["chunks"] += 1
            if delivered["chunks"] > 2:
                raise ConnectionError("the link dropped mid-copy")
        return real(frame)

    with pytest.raises(ConnectionError):
        sync.sync_from(source, "abc123", ask=flaky, into=dest)
    assert delivered["chunks"] == 3
    assert not (dest / "transcript.jsonl").exists(), "a partial copy was left as the session"
    assert list(dest.glob(".*.fetch")) == [], "the attempt's staging file was left behind"

    # And the retry is a clean, complete copy.
    result = sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert result["ok"] is True
    assert (dest / "transcript.jsonl").read_bytes() == (directory / "transcript.jsonl").read_bytes()
    assert list(dest.glob(".*.fetch")) == []


def test_an_interrupted_append_leaves_the_previous_complete_copy_alone(tmp_path: Path) -> None:
    """The M-5 defect as the reviewer measured it: a killed append must not truncate.

    The destination already holds a complete copy — the state a REPLICA is in when a
    refresh is cut off, and the copy a recovery promotes when the owner is gone. An
    append interrupted midway leaves that file byte-identical to what it was, and
    the next attempt re-verifies it with the owner and carries the delta.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    complete = (dest / "transcript.jsonl").read_bytes()

    appended = "".join(_row(index, "y" * 400) for index in range(3000, 3200))
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(appended)
    real = _ask(source)
    delivered = {"chunks": 0}

    def flaky(frame: dict[str, Any]) -> dict[str, Any]:
        if frame.get("phase") == "fetch":
            delivered["chunks"] += 1
            # THE FIRST fetch IS THE TRANSCRIPT'S OWN REGION (``pull`` always does
            # the transcript first), which is the append under test.
            if delivered["chunks"] >= 1:
                raise ConnectionError("the link dropped mid-append")
        return real(frame)

    with pytest.raises(ConnectionError):
        sync.sync_from(source, "abc123", ask=flaky, into=dest)
    assert (
        dest / "transcript.jsonl"
    ).read_bytes() == complete, "an interrupted append truncated the copy it was extending"
    # The retry carries ONLY the appended region, from the prefix the owner
    # verified: count the bytes that actually crossed for the transcript.
    held = {"bytes": 0}
    inner = _ask(source)

    def counting(frame: dict[str, Any]) -> dict[str, Any]:
        out = inner(frame)
        if frame.get("phase") == "fetch" and frame.get("name") == "transcript.jsonl":
            held["bytes"] += int(out.get("bytes") or 0)
        return out

    resumed = sync.sync_from(source, "abc123", ask=counting, into=dest)
    assert held["bytes"] == len(appended.encode())
    assert resumed["ok"] is True
    assert (dest / "transcript.jsonl").read_bytes() == (directory / "transcript.jsonl").read_bytes()


def test_a_resume_never_takes_the_destination_s_word_for_it(tmp_path: Path) -> None:
    """A partial file that is NOT the source's prefix is discarded, not appended to.

    THIS IS THE TEST THAT MAKES THE RESUME SAFE RATHER THAN HOPEFUL. ``_fetch_item``
    will continue from bytes already on disk only when the owner confirms its own
    first N bytes hash the same, so a destination whose copy has diverged (a failed
    earlier attempt, a hand-edited file, a source that was compacted in between)
    gets a fresh copy instead of a splice. Without the check the file below keeps
    its extra row and the two devices disagree about the conversation with nothing
    downstream able to tell.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    # The destination's copy diverges AND is SHORTER than the source, which is the
    # shape that reaches the resume path: a file at least as long as the source is
    # simply replaced, so only a short one can tempt an append.
    whole = (directory / "transcript.jsonl").read_bytes()
    divergent = whole[: len(whole) // 2].replace(b"line 1", b"LINE 1")
    assert len(divergent) < len(whole) and divergent != whole[: len(divergent)]
    (dest / "transcript.jsonl").write_bytes(divergent)

    result = sync.sync_from(source, "abc123", ask=_ask(source), into=dest)

    assert result["ok"] is True
    # EVERY byte of the file was sent again: the destination's 128 bytes were not
    # treated as a prefix (they hash to something the owner does not have), so the
    # copy is a full replace rather than a splice. (The store's blob and its sidecar
    # are identical on both ends, so ``held`` filters them out of the plan entirely
    # and they contribute nothing here either way.)
    assert result["resumed_bytes"] == 0
    assert result["bytes"] == len(whole)
    assert b"LINE 1" not in (dest / "transcript.jsonl").read_bytes()
    assert (dest / "transcript.jsonl").read_bytes() == whole
    assert (dest / "transcript.jsonl").read_bytes() == (directory / "transcript.jsonl").read_bytes()
    assert b"invented" not in (dest / "transcript.jsonl").read_bytes()


def test_a_torn_chunk_is_refused_and_never_reaches_the_copy(tmp_path: Path) -> None:
    source = tmp_path / "owner"
    source.mkdir()
    seed(source, "abc123")
    dest = tmp_path / "holder"
    real = _ask(source)

    def corrupting(frame: dict[str, Any]) -> dict[str, Any]:
        answer = real(frame)
        if frame.get("phase") == "fetch" and answer.get("bytes"):
            raw = bytearray(__import__("base64").b64decode(answer["data"]))
            raw[0] ^= 0xFF
            answer = {**answer, "data": __import__("base64").b64encode(bytes(raw)).decode()}
        return answer

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.sync_from(source, "abc123", ask=corrupting, into=dest)
    assert refusal.value.code == "digest_mismatch"


def test_a_stale_plan_is_refused_rather_than_spliced(tmp_path: Path) -> None:
    """A chunk asked for against a plan that no longer describes the source."""
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    plan = sync.build_manifest(source, "abc123")
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(50, "a turn landed between the plan and the fetch"))

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.serve_fetch(
            source,
            "abc123",
            plan=str(plan["plan_id"]),
            name="transcript.jsonl",
            offset=0,
        )
    assert refusal.value.code == "stale_plan"


def test_a_root_copy_set_file_that_is_a_link_is_refused_as_one(tmp_path: Path) -> None:
    """The refusal names the SHAPE, not a writer that does not exist.

    MEASURED (review round 3, NIT 2): ``title.json`` as a symlink refused with
    ``stale_plan`` — "the conversation changed while it was being copied" — because the
    stamp was taken through the link and the lstat comparison found the link's own size
    against a stamp for the file it points at. It refused (no data loss, no following of the
    link), so this is about the sentence: a person who reads "something changed" goes looking
    for a writer, and the thing to change is the link.

    A ``--keep`` copy and a replica take this path; a DELETING move is refused earlier, by the
    copy set's own shape rule (``test_a_symlinked_content_tree_is_refused_and_reported`` and
    ``test_a_move_of_a_session_whose_scratchpad_is_a_link_is_refused`` have that half).
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    outside = tmp_path / "elsewhere.json"
    outside.write_text('{"title": "not this session\'s"}\n', encoding="utf-8")
    (directory / "title.json").unlink()
    (directory / "title.json").symlink_to(outside)
    plan = sync.build_manifest(source, "abc123")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.serve_fetch(source, "abc123", plan=str(plan["plan_id"]), name="title.json", offset=0)

    assert "title.json" in refusal.value.message, refusal.value
    assert "symlink" in refusal.value.message, refusal.value
    assert "changed while it was being copied" not in refusal.value.message, refusal.value


def test_a_fetch_cannot_reach_outside_the_copy_set(tmp_path: Path) -> None:
    """The deny-list is enforced on the SERVE side, not just by the planner."""
    source = tmp_path / "owner"
    source.mkdir()
    seed(source, "abc123")
    plan = sync.build_manifest(source, "abc123")
    for name in (".session.pid", "subagent-roster.v1.json", "../transcript.jsonl"):
        with pytest.raises(sync.SyncRefused) as refusal:
            sync.serve_fetch(source, "abc123", plan=str(plan["plan_id"]), name=name, offset=0)
        assert refusal.value.code == "unknown_item"


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_a_replica_is_recovered_as_a_new_id_fork(tmp_path: Path) -> None:
    """INV-1's deliberate deviation: the copy NEVER comes back under the old id.

    A peer that spins down can come back. Promoting the replica under the original
    id is then two devices writing one conversation, and nothing downstream can
    tell which is the real one.
    """
    root = tmp_path / "holder"
    root.mkdir()
    seed(root, "9f3ac1e0b7d2")
    sync.sync_from(
        root,
        "9f3ac1e0b7d2",
        ask=_ask(root),
        owner_device="d_owner",
        into=sync.replica_dir(root, "9f3ac1e0b7d2"),
    )
    # The replica holds the copy; the session it came from is NOT on this device.
    (root / "sessions" / "9f3ac1e0b7d2").rename(tmp_path / "elsewhere")

    promoted = sync.promote_replica(root, "9f3ac1e0b7d2")

    new_id = promoted["session_id"]
    assert new_id != "9f3ac1e0b7d2"
    target = root / "sessions" / new_id
    assert (target / "transcript.jsonl").is_file()
    assert not (root / "sessions" / "9f3ac1e0b7d2").exists()
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.session.placement import read_stamp

    assert (target / FORK_BOUNDARY_NAME).is_file()
    stamp = read_stamp(root, new_id)
    assert stamp is not None
    assert stamp.origin["kind"] == "fork"
    assert stamp.origin["source_session_id"] == "9f3ac1e0b7d2"
    assert stamp.origin["source_device"] == "d_owner"
    assert stamp.replicas == []
    # The blobs reached the SHARED store, or the recovered transcript's images
    # would render broken.
    assert (root / "attachments" / f"{'0' * 32}.bin").is_file()
    # No liveness claim was left behind: it would name the promoting process.
    assert not (target / ".session.pid").exists()


def test_a_damaged_replica_is_never_recovered_as_a_session(tmp_path: Path) -> None:
    """Recovery verifies the replica against its CURSOR before it promotes anything.

    Measured before the fix (``p5c``): the reviewer cut a replica off partway through
    a replace — what an in-place ``"wb"`` leaves after a kill — and the recovery
    produced a session of **8,969 bytes ending mid-row**, while the cursor still
    reported **26,886** verified bytes. This is the path used when the OWNER is gone,
    so that copy was the last one and it was adopted as a conversation.

    The cursor is the replica's own proof of completeness (``sync_from`` writes it
    only after every byte verified), so it is what recovery has to check. The damaged
    bytes are NOT swept: they are the only copy left, and a refusal that deletes them
    turns a recoverable conversation into a lost one.
    """
    root = tmp_path / "owner"
    root.mkdir()
    directory = seed(root, "abc123", rows=200)
    sync.sync_from(
        root,
        "abc123",
        ask=_ask(root),
        owner_device="d_owner",
        into=sync.replica_dir(root, "abc123"),
    )
    replica = sync.replica_dir(root, "abc123")
    whole = (replica / "transcript.jsonl").read_bytes()
    cursor = sync.read_replica_cursor(root, "abc123")["cursor"]
    assert cursor["prefix_bytes"] == len(whole)

    damaged = whole[: len(whole) // 3 + 7]
    (replica / "transcript.jsonl").write_bytes(damaged)

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.promote_replica(root, "abc123")

    assert refusal.value.code == "incomplete_replica", refusal.value
    assert str(len(damaged)) in refusal.value.message
    assert str(len(whole)) in refusal.value.message, "the refusal names the length it expected"
    assert (replica / "transcript.jsonl").read_bytes() == damaged, "the last copy was swept"
    # NOTHING WAS PROMOTED: the only directory under sessions/ is the fixture's own.
    assert sorted(child.name for child in (root / "sessions").iterdir()) == ["abc123"]
    assert directory.is_dir()


def test_a_replica_with_no_cursor_is_never_recovered_as_a_session(tmp_path: Path) -> None:
    """A directory of bytes nobody verified is not a conversation.

    The cursor is written only after a full verified pull, so its ABSENCE means these
    bytes were never checked against the owner's. Promoting them would present an
    unverified copy as the session, which is what "never a partial copy as a session"
    means in its strongest form.
    """
    root = tmp_path / "owner"
    root.mkdir()
    replica = sync.replica_dir(root, "abc123")
    replica.mkdir(parents=True)
    (replica / "transcript.jsonl").write_text('{"id": "e1", "type": "user"}\n', encoding="utf-8")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.promote_replica(root, "abc123")

    assert refusal.value.code == "incomplete_replica", refusal.value
    assert not (root / "sessions").exists() or not list((root / "sessions").iterdir())


def test_a_replica_is_never_recovered_under_the_owner_s_id(tmp_path: Path) -> None:
    """``new_id=<the original>`` is refused by the function, not left to its caller.

    Measured before the fix (``p1d``): with the local directory absent,
    ``promote_replica(..., new_id="abc123")`` happily produced a session under the
    OWNER's id. The only caller mints a fresh id, so the product could not reach it —
    and that is exactly why the rule belongs here: a rule enforced in the caller is
    one the next caller inherits by accident, and two devices holding one id is the
    ambiguity the whole design exists to prevent.
    """
    root = tmp_path / "owner"
    root.mkdir()
    seed(root, "abc123")
    sync.sync_from(
        root,
        "abc123",
        ask=_ask(root),
        owner_device="d_owner",
        into=sync.replica_dir(root, "abc123"),
    )
    (root / "sessions" / "abc123").rename(tmp_path / "away")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.promote_replica(root, "abc123", new_id="abc123")

    assert refusal.value.code == "in_progress", refusal.value
    assert not (root / "sessions" / "abc123").exists()


def test_recovery_refuses_when_there_is_nothing_synced(tmp_path: Path) -> None:
    with pytest.raises(sync.SyncRefused) as refusal:
        sync.promote_replica(tmp_path, "never-synced")
    assert refusal.value.code == "no_replica"


# ---------------------------------------------------------------------------
# The owner's watcher
# ---------------------------------------------------------------------------


class _FakeServer:
    """The watcher's whole surface: a root, a dial, and a request number."""

    def __init__(self, root: Path, pushed: list[tuple[str, str, str]]) -> None:
        self.root = root
        self.identity = type("I", (), {"device_id": "d_me"})()
        self._pushed = pushed
        self._req = 100

    def _next_relay_req(self) -> int:
        self._req += 1
        return self._req

    def _member_name(self, device_id: str) -> str:
        return device_id

    def _ensure_link(self, device_id: str) -> Any:
        holder = self

        class _Link:
            def request(self, frame: dict[str, Any], timeout: float | None = None) -> Any:
                holder._pushed.append(
                    (device_id, str(frame.get("session_id") or ""), str(frame.get("phase") or ""))
                )
                return {"op": "ack", "req": frame.get("req"), "detail": {"acknowledged": True}}

        return _Link()


def _publish_live_record(root: Path, session_id: str) -> None:
    """A REAL registry record naming THIS process, so a session reads as live.

    The watcher's second trigger is the runtime's record DISAPPEARING, and a fake
    ``live`` set would test the fake. Publishing a record whose pid is this process
    makes ``registry.scan`` classify it live for the ordinary reason, and
    ``registry.unpublish`` then models the idle exit exactly.
    """
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            session_id=session_id,
            kind="tui",
            cwd=str(root),
            conversation_name="",
            model_label="",
            control_port=0,
            control_key="",
        ),
        root,
    )


def test_the_watcher_debounces_then_flushes_on_the_idle_exit(tmp_path: Path) -> None:
    """Cadence: one push per quiet period, and one immediately when the runtime goes.

    Driven through ``tick(now=…)`` rather than by sleeping: the debounce window is
    the class's whole behaviour, and a test that waits 30 real seconds for it is a
    test nobody runs twice.
    """
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )
    from local_operator.session.runtime import registry

    push: list[tuple[str, str, str]] = []
    server = _FakeServer(tmp_path, push)
    seed(tmp_path, "abc123")
    write_stamp(
        tmp_path,
        MeshStamp(
            session_id="abc123",
            network_id="n1",
            home_device="d_me",
            placement=SessionPlacement(mode="peer", network_id="n1", home_device="d_me"),
            replicas=["d_holder"],
        ),
    )
    _publish_live_record(tmp_path, "abc123")
    # The watcher's whole surface is four methods on the relay, so a stand-in IS the
    # point of this test: the stand-in records the pushes and answers the dial.
    settings = sync.SyncSettings(debounce_s=30.0, tick_s=15.0)
    watcher = sync.SyncWatcher(server, settings)  # type: ignore[arg-type]
    transcript = tmp_path / "sessions" / "abc123" / "transcript.jsonl"

    assert watcher.tick(now=1000.0) == []  # first sight: nothing has changed yet

    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(_row(60, "a turn landed"))
    assert watcher.tick(now=1010.0) == []  # changed, but not quiet yet
    pushed = watcher.tick(now=1045.0)  # 35 s of quiet
    assert pushed == [("abc123", "quiet")]
    assert push and push[-1][2] == "available"

    # No new change: no second push, however many ticks pass.
    first = len(push)
    assert watcher.tick(now=1100.0) == []
    assert watcher.tick(now=1200.0) == []
    assert len(push) == first

    # THE IDLE EXIT: the runtime's record went away, so the last turn's bytes are
    # flushed NOW rather than after another debounce. This is the design's whole
    # answer to "the final message before idle", and it needs no runtime change.
    registry.unpublish(os.getpid(), tmp_path)
    flushed = watcher.tick(now=1201.0)
    assert flushed == [("abc123", "idle-exit")]
    assert len(push) == first + 1


def test_the_watcher_says_nothing_about_a_session_without_replicas(tmp_path: Path) -> None:
    """A stamp with no holders means no watcher work: this is the 0-peer case."""
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )

    push: list[tuple[str, str, str]] = []
    server = _FakeServer(tmp_path, push)
    seed(tmp_path, "abc123")
    write_stamp(
        tmp_path,
        MeshStamp(
            session_id="abc123",
            network_id="n1",
            home_device="d_me",
            placement=SessionPlacement(mode="peer", network_id="n1", home_device="d_me"),
            replicas=[],
        ),
    )
    settings = sync.SyncSettings(debounce_s=30.0, tick_s=15.0)
    watcher = sync.SyncWatcher(server, settings)  # type: ignore[arg-type]
    assert watcher.tick(now=1000.0) == []
    assert watcher.tick(now=5000.0) == []
    assert push == []


def test_the_served_bytes_are_the_ones_the_plan_described(tmp_path: Path) -> None:
    """A fetch serves the VARIANT ITS PLAN WAS BUILT WITH, not the session's current state.

    The two variants of a transcript differ for a TORN TAIL: a move carries every byte (there
    is no next sync — the source is deleted), while a replica of a live session carries the
    safe region and lets the next sync bring the tail. They are served from the same file, so
    the only thing that can say which bytes a given plan described is the plan — and the
    holder verifies what it receives against the digest ITS plan carried.

    The case this protects: a replica pull that races a MOVE of the same session. The journal
    says a move is in flight, but this holder's plan is the safe-region variant; serving it
    the raw bytes would hand it a file whose digest is not the one it will check, so the pull
    would fail with a `digest_mismatch` instead of simply succeeding.
    """
    from local_operator.session.placement import write_handoff_entry

    source = tmp_path / "owner"
    source.mkdir()
    directory = seed(source, "abc123")
    with (directory / "transcript.jsonl").open("ab") as handle:
        handle.write(b'{"id": "e99", "type": "assist')  # a torn tail
    # A DELETING move is in flight on this device, which is what makes the raw variant
    # reachable at all.
    write_handoff_entry(
        source,
        "abc123",
        {
            "role": "source",
            "phase": "prepared",
            "to_device": "d_other",
            "instance_id": "i_probe",
            "mode": "move",
            "at": 1.0,
        },
    )

    replica_plan = sync.build_manifest(source, "abc123")
    raw_plan = sync.build_manifest(source, "abc123", whole_transcript=True)

    for plan in (replica_plan, raw_plan):
        served = sync.serve_fetch(
            source,
            "abc123",
            plan=str(plan["plan_id"]),
            name="transcript.jsonl",
            offset=0,
            limit=1 << 20,
        )
        payload = base64.b64decode(served["data"])
        assert (
            sync.sha256_bytes(payload) == plan["transcript"]["digest"]
        ), "a fetch served bytes its own plan does not describe"
    # And the two really are different, or this test proves nothing.
    assert replica_plan["transcript"]["digest"] != raw_plan["transcript"]["digest"]


def test_replica_recovery_requires_local_authorization_of_retained_team(tmp_path: Path) -> None:
    from local_operator.network.move_team import TeamIdentityRefused, source_offer
    from local_operator.resume import read_session_attachment, write_session_attachment
    from local_operator.teams import TeamEditFields, TeamRegistry

    root = tmp_path / "owner"
    root.mkdir()
    original = seed(root, "abc123", rows=4)
    team = TeamRegistry(root).create_team(TeamEditFields(name="recovery-team"))
    write_session_attachment(original, team=team.name, agent="manager", goal="keep")
    sync.sync_from(
        root,
        "abc123",
        ask=_ask(root),
        owner_device="d_owner",
        into=sync.replica_dir(root, "abc123"),
    )
    result = sync.promote_replica(root, "abc123")
    target = root / "sessions" / result["session_id"]
    assert read_session_attachment(target) == read_session_attachment(original)
    with pytest.raises(TeamIdentityRefused, match=team.name):
        source_offer(root, target, supported=True)
