"""Recent turn lookups on a suffix-resident journal must not rehydrate history."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import session_factory
from local_operator.session import attention
from local_operator.session.transcript import (
    Transcript,
    TranscriptEntry,
    _StalePrefix,
    entries_newest_first,
    newest_entry_by_id,
    user_entries_newest_first,
)


def _message(key: str, text: str, role: str = "user", *, image: bool = False) -> TranscriptEntry:
    content = [{"type": "text", "text": text}]
    if image:
        content.append({"attachment": "synthetic", "mime_type": "image/png"})
    return TranscriptEntry(key, 1.0, "message", {"role": role, "content": content})


def _write(root: Path, *prefix: TranscriptEntry, summary: str = "summary") -> Path:
    directory = root / "sessions" / "synthetic"
    directory.mkdir(parents=True)
    rows = [
        *prefix,
        _message("anchor", "answer", "assistant"),
        TranscriptEntry(
            "marker", 2.0, "compaction", {"first_kept_entry_id": "anchor", "summary": summary}
        ),
        _message("chrome", "[model switch] synthetic"),
    ]
    (directory / "transcript.jsonl").write_text("".join(row.to_json() + "\n" for row in rows))
    return directory


def _decoded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # Count actual bodies, not just calls to entries(): an unbounded reverse
    # scan can leave the materialisation counter at zero and still read them all.
    decoded: list[str] = []
    original = TranscriptEntry.from_json

    def observe(line: str, **kwargs: Any) -> TranscriptEntry | None:
        entry = original(line, **kwargs)
        if entry is not None:
            decoded.append(entry.id)
        return entry

    monkeypatch.setattr(TranscriptEntry, "from_json", staticmethod(observe))
    return decoded


def test_chrome_and_four_sparse_users_skip_unrelated_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = [_message("old", "outside the window", image=True)]
    for i in range(4):
        prefix.append(_message(f"u{i}", f"request {i}", image=i == 0))
        prefix.extend(_message(f"t{i}-{j}", "result", "tool") for j in range(50))
    prefix.append(_message("notice", "[session incident] synthetic"))
    directory = _write(tmp_path, *prefix)
    with closing(Transcript(directory)) as journal:
        assert journal.prefix_rows == len(prefix)
        decoded = _decoded(monkeypatch)
        assert session_factory._knowledge_task_id(journal, journal.latest_user_entry()) == "u3"
        assert session_factory._latest_user_query(journal) == "request 3\nsummary"
        context = session_factory._image_routing_context(journal)
        assert context and context.splitlines()[-4:] == [
            f"{int(i == 0)} attached reference image(s): request {i}" for i in range(4)
        ]
        assert journal.full_materialisations == 0
        assert set(decoded) == {"notice", "u3", "u2", "u1", "u0"}


def test_warm_sidecar_discovers_only_as_far_as_needed_and_reuses_verified_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _write(
        tmp_path,
        _message("outside", "not needed"),
        _message("image", "old picture", image=True),
        _message("two", "second"),
        _message("three", "third"),
        _message("between", "result", "tool"),
        _message("four", "fourth"),
        _message("four", "reused id", "tool"),
        _message("later", "result", "tool"),
    )
    with closing(Transcript(directory)) as cold:
        expected = session_factory._image_routing_context(cold)
        assert expected and "old picture" in expected
    with closing(Transcript(directory)) as warm:
        decoded = _decoded(monkeypatch)
        assert session_factory._knowledge_task_id(warm, warm.latest_user_entry()) == "four"
        assert decoded == ["four", "four"]
        decoded.clear()
        assert session_factory._image_routing_context(warm) == expected
        assert decoded == ["four", "between", "three", "two", "image"]
        decoded.clear()
        assert session_factory._image_routing_context(warm) == expected
        assert decoded == ["four", "three", "two", "image"]
        assert warm.full_materialisations == 0
        # Even after learning the positions, never trust an unverified body.
        warm.path.write_bytes(warm.path.read_bytes().replace(b'"image"', b'"wrong"'))
        with pytest.raises(_StalePrefix):
            list(user_entries_newest_first(warm))


def test_collapsed_slots_and_blank_marker_keep_the_older_summary_and_image_only_owner(
    tmp_path: Path,
) -> None:
    snapshot = {"custom_type": "todo_snapshot"}
    directory = _write(
        tmp_path,
        TranscriptEntry("dropped", 1.0, "custom", snapshot),
        _message("older", "not the owner"),
        TranscriptEntry(
            "old-marker",
            1.5,
            "compaction",
            {"preserve_data": {"snapcompact": {"text_tail": "edge"}}},
        ),
        _message("image", "", image=True),
        TranscriptEntry("retained", 1.6, "custom", snapshot),
        summary=" ",
    )
    with closing(Transcript(directory)) as journal:
        assert journal.prefix_rows == 4
        assert session_factory._knowledge_task_id(journal, journal.latest_user_entry()) == "image"
        assert session_factory._latest_user_query(journal) == "edge"
        assert [e.id for e in user_entries_newest_first(journal)] == ["chrome", "image", "older"]
        assert journal.full_materialisations == 0


def test_no_prefix_users_or_matching_id_needs_no_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _write(tmp_path, _message("answer", "ok", "assistant"))
    for _ in range(2):  # cold scan then witnessed sidecar
        with closing(Transcript(directory)) as journal, monkeypatch.context() as patch:
            decoded = _decoded(patch)
            assert session_factory._image_routing_context(journal) is None
            assert session_factory._knowledge_task_id(journal, journal.latest_user_entry()) is None
            assert session_factory._latest_user_query(journal) == "summary"
            assert newest_entry_by_id(journal, "missing") is None
            assert not decoded
            assert journal.full_materialisations == 0


def test_doubles_keep_entries_only_and_split_history_semantics() -> None:
    rows = [_message("first", "task", image=True), _message("notice", "[model switch] test")]
    legacy = SimpleNamespace(entries=lambda: rows)
    split = SimpleNamespace(
        entries=lambda: rows, live_entries=lambda: rows[-1:], has_prefix=True, prefix_rows=1
    )
    for journal in (legacy, split):
        assert list(entries_newest_first(journal)) == rows[::-1]
        assert session_factory._knowledge_task_id(journal, rows[-1]) == "first"
        assert session_factory._latest_user_query(journal) == "task"
        assert session_factory._image_routing_context(journal)
        assert newest_entry_by_id(journal, "first") is rows[0]
        assert newest_entry_by_id(journal, "missing") is None


def test_newest_first_stops_at_requested_row_and_validates_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _write(tmp_path, _message("old", "one"), _message("new", "two"))
    with closing(Transcript(directory)) as journal:
        decoded = _decoded(monkeypatch)
        walk = entries_newest_first(journal)
        assert [next(walk).id for _ in range(3)] == ["chrome", "marker", "anchor"]
        assert not decoded
        assert next(walk).id == "new"
        assert decoded == ["new"]
        assert [row.id for row in walk] == ["old"]
        assert journal.full_materialisations == 0
        other = tmp_path / "replacement"
        other.write_bytes(journal.path.read_bytes().replace(b'"new"', b'"bad"'))
        other.replace(journal.path)
        with pytest.raises(_StalePrefix):
            list(entries_newest_first(journal))
        assert session_factory._knowledge_task_id(journal, journal.latest_user_entry()) == "chrome"
        assert session_factory._latest_user_query(journal) == ""
        assert session_factory._image_routing_context(journal) is None


@pytest.mark.parametrize("key", ["missing", "reply"])
def test_attention_joins_only_the_last_matching_prefix_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    older = _message("reply", "old", "assistant")
    newer = _message("reply", "new", "assistant")
    newer.ts = 3.0
    directory = _write(tmp_path, older, newer, _message("later", "other"))
    store = attention.AttentionStore(tmp_path / "attention.db")
    (tmp_path / "mobile-seen.json").write_text(json.dumps({"sessions": {"synthetic": 2.0}}))
    with closing(Transcript(directory)) as journal:
        # Replay can synthesize the final message. Its id need not be resident
        # or even correspond to a journal row. Only a real match can be unseen.
        final = SimpleNamespace(id=key, role="assistant", text="result", tool_calls=[])
        monkeypatch.setattr(journal, "build_llm_history", lambda: [final])
        decoded = _decoded(monkeypatch)
        attention.bootstrap_transcript(journal, store)
        state = store.state(attention.conversation_identity(directory))
        assert bool(state["completion_token"]) is (key == "reply")
        assert state["unseen"] is (key == "reply")
        assert journal.full_materialisations == 0
        assert decoded == (["reply"] if key == "reply" else [])
