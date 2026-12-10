"""Work and identity contracts of the shared retained-media lookup."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import pytest

from local_operator.session.compression import PLAIN_FILENAME
from local_operator.session.media import session_media
from local_operator.session.transcript import TranscriptEntry


def _assistant(entry_id: str, call_id: str) -> TranscriptEntry:
    return TranscriptEntry(
        entry_id, 0, "message", {"role": "assistant", "tool_calls": [{"id": call_id}]}
    )


def _result(entry_id: str, call_id: str, data: bytes) -> TranscriptEntry:
    return TranscriptEntry(
        entry_id,
        0,
        "message",
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": [{"data": base64.b64encode(data).decode()}],
        },
    )


def _journal(root: Path) -> Path:
    path = root / "sessions" / "media" / PLAIN_FILENAME
    path.parent.mkdir(parents=True)
    return path


def _image(root: Path, ref: str) -> bytes | None:
    image = session_media(root, "media", ref, 0, "image")
    return None if image is None else image.read(0, image.total)


def test_deep_media_lookup_reads_the_journal_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _journal(tmp_path)
    call_id = "provider:call"
    padding = [
        _result(f"padding-{i}", "unrelated", b"x" * 8192) for i in range(650)
    ]  # older than six legacy pages, even without the byte padding
    rows = [_assistant("parent:1", call_id), _result("retained", call_id, b"image"), *padding]
    path.write_text("".join(row.to_json() + "\n" for row in rows), encoding="utf-8")
    size = path.stat().st_size
    original_open = Path.open
    original_parse = TranscriptEntry.from_json
    opens = bytes_read = padding_parses = 0

    class CountedJournal:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __iter__(self):
            nonlocal bytes_read
            for raw in self.handle:
                bytes_read += len(raw)
                yield raw

        def read(self, *args):
            nonlocal bytes_read
            raw = self.handle.read(*args)
            bytes_read += len(raw)
            return raw

        def readline(self, *args):
            nonlocal bytes_read
            raw = self.handle.readline(*args)
            bytes_read += len(raw)
            return raw

    def count_open(self, mode="r", *args, **kwargs):
        nonlocal opens
        handle = original_open(self, mode, *args, **kwargs)
        if self == path and mode == "rb":
            opens += 1
            return CountedJournal(handle)
        return handle

    def count_parse(line: str, *, warn_malformed: bool = True):
        nonlocal padding_parses
        if line.startswith('{"id":"padding-'):
            padding_parses += 1
        return original_parse(line, warn_malformed=warn_malformed)

    monkeypatch.setattr(Path, "open", count_open)
    monkeypatch.setattr(TranscriptEntry, "from_json", staticmethod(count_parse))
    for ref in (f"parent:1:{call_id}", f"tc-{call_id}", "retained", f"wrong:parent:{call_id}"):
        opens = bytes_read = padding_parses = 0
        assert _image(tmp_path, ref) == (None if ref.startswith("wrong:") else b"image")
        # Count work, not milliseconds. The original miss/repage path reopens
        # and rereads these same bytes and parses unrelated result payloads.
        assert (opens, bytes_read, padding_parses) == (1, size, 0)


@pytest.mark.parametrize("archived", [False, True])
def test_shared_media_newest_result_parent_and_prune_proofs(tmp_path: Path, archived: bool):
    path = _journal(tmp_path)
    long_parent = "parent:one"
    call_id = 'prov:él/"'
    composite = f"{long_parent}:{call_id}"
    other_call = f"one:{call_id}"
    newer = _result("new-result", call_id, b"new")
    # Exercise rows outside the writer layout and JSON-escaped key/value text;
    # the byte filter may only admit candidates, never grant by itself.
    foreign = json.dumps(json.loads(newer.to_json()), sort_keys=True, ensure_ascii=False)
    escaped = (
        _result("escaped-result", "e:caped", b"escaped")
        .to_json()
        .replace('"tool_call_id":"e:caped"', r'"tool_call_\u0069d":"e\u003acaped"')
    )
    rows = [
        _assistant("parent", other_call).to_json(),
        _result("short-result", other_call, b"short").to_json(),
        _assistant(long_parent, call_id).to_json(),
        _result("old-result", call_id, b"old").to_json(),
        foreign,
        escaped,
        _assistant("forged", "different").to_json(),
        _assistant("missing", "parent:no-result").to_json(),
        _assistant("missing:parent", "no-result").to_json(),
        _result("shadow", "parent:no-result", b"must not borrow").to_json(),
        TranscriptEntry("marker", 0, "prune", {"target": "latest-pruned"}).to_json(),
        _result("older-unpruned", "pruned", b"must not fall back").to_json(),
        _result("latest-pruned", "pruned", b"must not serve").to_json(),
        _result("tc-raw", "irrelevant", b"exact").to_json(),
        _result("other-raw", "raw", b"must not shadow exact").to_json(),
    ]
    body = ("\n".join(rows) + "\n").encode()
    archive = path.with_suffix(path.suffix + ".gz")
    if archived:
        archive.write_bytes(gzip.compress(body))
    else:
        path.write_bytes(body)

    assert _image(tmp_path, composite) == b"new"
    assert _image(tmp_path, f"tc-{call_id}") == b"new"
    assert _image(tmp_path, "old-result") == b"old"
    assert _image(tmp_path, "tc-e:caped") == b"escaped"
    assert _image(tmp_path, "tc-raw") == b"exact"
    for ref in (f"forged:{call_id}", "missing:parent:no-result", "latest-pruned", "tc-pruned"):
        assert _image(tmp_path, ref) is None
    if archived:
        assert archive.is_file() and not path.exists()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("append", b"old"),
        ("after-eof", b"old"),
        ("result", b"new"),
        ("prune", None),
        ("replace", None),
    ],
)
def test_retained_media_live_append_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, expected: bytes | None
):
    path = _journal(tmp_path)
    retained = _result("retained", "call", b"old")
    body = _assistant("parent", "call").to_json() + "\n" + retained.to_json() + "\n"
    path.write_text(body, encoding="utf-8")
    parse = TranscriptEntry.from_json
    stat = Path.stat
    seen = changed = False

    def mutate():
        nonlocal changed
        assert not changed
        changed = True
        if change == "replace":
            replacement = path.with_suffix(".replacement")
            replacement.write_text(body, encoding="utf-8")
            replacement.replace(path)  # same bytes, but the old descriptor is no longer authority
            return
        if change == "prune":
            entry = TranscriptEntry("marker", 0, "prune", {"target": retained.id})
        elif change == "result":
            entry = _result("appended", "call", b"new")
        else:
            entry = _result("unrelated", "other", b"other")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(entry.to_json() + "\n")

    def intercept_parse(line: str, *, warn_malformed: bool = True):
        nonlocal seen
        row = parse(line, warn_malformed=warn_malformed)
        if row is not None and row.id == retained.id:
            seen = True
            if change != "after-eof":
                mutate()
        return row

    def intercept_stat(self, *args, **kwargs):
        if self == path and seen and not changed and change == "after-eof":
            mutate()
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(TranscriptEntry, "from_json", staticmethod(intercept_parse))
    monkeypatch.setattr(Path, "stat", intercept_stat)
    assert _image(tmp_path, "parent:call") == expected
    assert seen and changed
