"""One conversation-side state, independent of projection, rendering or process."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from local_operator.harness.types import Message
from local_operator.session import checklist, compression
from local_operator.session.transcript import Transcript

TEXT = """# Packing list
- [ ] Tea
- [x] Coffee
- [X] Coffee
  - [ ] **Cup** [link](https://example.test)
- bullet

```md
- [ ] Code
```
- [ ] 🍵"""


def _change(**fields):
    return checklist.Change.model_validate(
        dict(message_id="answer", index=0, source="1a9c9c70", checked=True, expected_revision=0)
        | fields
    )


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    journal = Transcript(tmp_path)
    asyncio.run(
        journal.append_messages(
            [
                Message.user(TEXT, id="question"),
                Message.assistant(TEXT, id="answer"),
                Message.assistant(TEXT, id="revision"),
            ]
        )
    )
    journal.close()
    return tmp_path


def test_portable_source_and_valid_list_items_only():
    items = checklist.markers(TEXT.replace("\n", "\r\n"))
    assert [(m.index, m.initial) for m in items.values()] == [
        (0, False),
        (1, True),
        (2, True),
        (3, False),
        (5, False),
    ]
    assert {m.source for m in items.values()} == {"1a9c9c70"}
    assert not checklist.markers("    - [x] indented code\n\n~~~\n* [ ] fenced\n~~~")


def test_simultaneous_changes_survive_restart_and_retries(directory):
    before = (directory / "transcript.jsonl").read_bytes()
    assert checklist.update(directory, _change(checked=False)) == checklist.State()
    assert not (directory / "checklist.json").exists()
    writes = [
        _change(),
        _change(index=1, checked=False),
        _change(message_id="revision", index=2, checked=False),
    ]
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda change: checklist.update(directory, change), writes))
    state = checklist.read(directory)
    assert state.revision == 3
    assert state.items["answer"]["0"].checked is True
    assert state.items["answer"]["1"].checked is False
    assert state.items["revision"]["2"].checked is False
    assert set(state.items["revision"]) == {"2"}
    assert checklist.update(directory, _change()) == state
    rev = state.items["answer"]["0"].revision
    with pytest.raises(checklist.Conflict):
        checklist.update(directory, _change(checked=False))
    cleared = checklist.update(directory, _change(checked=False, expected_revision=rev))
    assert cleared.items["answer"]["0"].checked is None
    with pytest.raises(checklist.Conflict):
        checklist.update(directory, _change())
    assert (directory / "transcript.jsonl").read_bytes() == before
    assert b"Coffee" not in (directory / "checklist.json").read_bytes()


def test_checklist_travels_in_the_session_copy_set(tmp_path: Path) -> None:
    from local_operator.network import sync

    session_id = "a123456789bc"
    directory = sync.session_dir(tmp_path, session_id)
    directory.mkdir(parents=True)
    (directory / checklist._FILE).write_text(checklist.State().model_dump_json())
    assert sync.copy_set(tmp_path, session_id) == [checklist._FILE]


def test_rejects_foreign_stale_and_example_changes(directory):
    for message in ("missing", "question"):
        with pytest.raises(KeyError):
            checklist.update(directory, _change(message_id=message))
    for change in (_change(index=4), _change(index=9), _change(source="ffffffff")):
        with pytest.raises(checklist.Conflict):
            checklist.update(directory, change)
    assert not (directory / "checklist.json").exists()
    (directory / "checklist.json").write_text("broken")
    with pytest.raises(OSError):
        checklist.update(directory, _change())
    assert (directory / "checklist.json").read_text() == "broken"


def test_conflict_reasons_identify_index_source_and_revision(directory):
    final_source = next(m.source for m in checklist.markers(TEXT).values() if m.index == 0)
    with pytest.raises(checklist.Conflict) as unknown_index:
        checklist.update(directory, _change(index=99))
    assert unknown_index.value.reason == "index"
    assert unknown_index.value.source is None

    with pytest.raises(checklist.Conflict) as stale_source:
        checklist.update(directory, _change(source="ffffffff", expected_revision=0))
    assert stale_source.value.reason == "source"
    assert stale_source.value.source == final_source
    assert stale_source.value.revision == 0

    # Source recovery with the returned stamp and unchanged revision succeeds.
    healed = checklist.update(
        directory,
        _change(source=stale_source.value.source, expected_revision=0),
    )
    assert healed.items["answer"]["0"].checked is True

    with pytest.raises(checklist.Conflict) as stale_revision:
        checklist.update(directory, _change(checked=False, expected_revision=0))
    assert stale_revision.value.reason == "revision"
    assert stale_revision.value.revision == healed.items["answer"]["0"].revision


def test_archive_is_read_only_even_when_ticking_a_saved_answer(directory):
    outcome = compression.compress_session(directory)
    assert outcome.status == "compressed", outcome
    archive = compression.archive_path(directory)
    assert archive is not None
    before = archive.read_bytes()
    assert checklist.update(directory, _change()).revision == 1
    assert archive.read_bytes() == before
    assert not (directory / compression.PLAIN_FILENAME).exists()
