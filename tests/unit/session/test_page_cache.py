"""The process-wide decoded-page cache: identity, single-flight, and its bounds.

Four properties, and each test here is one of them:

* a hit reads NOTHING (asserted on a counting instrument, never on a clock);
* the key is the FILE'S IDENTITY, so a same-size replacement by a different
  inode returns the new content while a rollback that restores the old bytes may
  legitimately hit;
* concurrent callers for one key share ONE read — and a follower after an append
  does not get the stale rows;
* the byte bound is a working instrument, which takes a walker that descends
  into the page rather than stopping at it.

House rules apply throughout: no ``sleep``-then-assert, no wall-clock threshold
(a numeric ceiling here would measure the machine — this box runs at load
average ~200), and every wait is on a completion the code itself publishes.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.session import page_cache as page_cache_module
from local_operator.session.page_cache import (
    PAGE_CACHE_ENTRIES,
    PageKey,
    TranscriptPageCache,
    load_transcript_page,
    page_cache,
    page_key,
    retained_bytes,
)
from local_operator.session.transcript import (
    ENTRY_MESSAGE,
    TRANSCRIPT_FILENAME,
    TranscriptEntry,
    read_transcript_page,
)

#: Loop turns a follower needs to JOIN an in-flight read. Its join is a loop
#: step with no I/O behind it, so a turn count is the honest bound: contention
#: stretches how long a turn takes, never how many the join needs (AGENTS.md,
#: "Wait on the event, never on the clock").
_JOIN_TURNS = 8

#: Backstop for a wait that must never time out. Not a latency budget: the
#: assertion is always the state the wait produces, and this only turns a
#: regression into a named failure instead of a hung suite.
_BACKSTOP_S = 30.0


def _journal(directory: Path, ids: list[str]) -> Path:
    """Write ``ids`` as one message row each, in order, and return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TRANSCRIPT_FILENAME
    path.write_text(
        "".join(
            TranscriptEntry(
                row_id,
                float(index),
                ENTRY_MESSAGE,
                {"role": "user", "content": row_id},
            ).to_json()
            + "\n"
            for index, row_id in enumerate(ids)
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.asyncio
async def test_equal_size_rewrite_does_not_reuse_an_old_page_witness(tmp_path):
    directory = tmp_path / "rewrite"
    path = _journal(directory, ["a", "b"])
    original = await load_transcript_page(directory, limit=10)
    before = path.stat()
    _journal(directory, ["c", "d"])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert (path.stat().st_ino, path.stat().st_size) == (before.st_ino, before.st_size)
    changed = await load_transcript_page(directory, limit=10)
    assert _ids(changed) == ["c", "d"]
    assert changed.source_signature != original.source_signature


def _key(directory: Path, **kwargs: Any) -> PageKey:
    """``page_key`` for a journal this test just wrote: the absent arm cannot be taken."""
    key = page_key(directory, **kwargs)
    assert key is not None, "the fixture's journal is missing"
    return key


def _ids(page: Any) -> list[str]:
    return [row.id for row in page.entries]


@pytest.mark.asyncio
async def test_a_hit_reads_nothing_and_returns_the_same_page(tmp_path, monkeypatch):
    """The cache's whole purpose, asserted where a clock cannot fake it.

    One read for two loads, counted at the reader. The name of the mutation this
    catches is "the key lost a field" or "put() never stored anything": either
    one makes the second load a MISS and takes the count to two.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c"])
    reads = 0
    real = page_cache_module.read_transcript_page

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(page_cache_module, "read_transcript_page", counting)

    first = await load_transcript_page(directory, limit=10)
    second = await load_transcript_page(directory, limit=10)

    assert reads == 1, "the second load went back to disk"
    assert _ids(second) == ["a", "b", "c"]
    assert second is first
    assert page_cache().hits == 1 and page_cache().misses == 1


@pytest.mark.asyncio
async def test_a_miss_sizes_the_page_off_the_event_loop(tmp_path, monkeypatch):
    """The admission walk runs in the read worker, never on the serving loop.

    PR #4012 gate (full-suite run 43701985694): ``retained_bytes`` on the loop
    was the cold open's whole worst tick -- 323 ms of loop-thread CPU on a CI
    coverage shard. Asserted by thread identity, not a clock: the walk must
    still RUN (the page is admitted at the figure it measured) and must not run
    on the thread that drives this coroutine.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c"])
    sized_on: list[int] = []
    real = page_cache_module.retained_bytes

    def recording(value: object, limit: int) -> int | None:
        sized_on.append(threading.get_ident())
        return real(value, limit)

    monkeypatch.setattr(page_cache_module, "retained_bytes", recording)
    loop_thread = threading.get_ident()

    page = await load_transcript_page(directory, limit=10)

    assert _ids(page) == ["a", "b", "c"]
    assert (
        sized_on and loop_thread not in sized_on
    ), f"the page was sized on thread(s) {sized_on}, including the loop's {loop_thread}"
    key = _key(directory, limit=10)
    assert page_cache().entry_count == 1 and page_cache().accounted_bytes == real(
        (key, page), page_cache().admit_limit
    ), "the worker's figure must be the one the cache accounted"


@pytest.mark.asyncio
async def test_a_cursor_page_and_a_tail_page_of_one_file_do_not_collide(tmp_path):
    """The cursor fields are part of the key, not decoration on it."""
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c", "d"])

    tail = await load_transcript_page(directory, limit=4)
    before = await load_transcript_page(directory, before_id="c", limit=4)
    through = await load_transcript_page(directory, through_id="b", limit=4)

    assert _ids(tail) == ["a", "b", "c", "d"]
    assert _ids(before) == ["a", "b"]
    assert _ids(through) == ["a", "b"]
    # …and the tail page is still the same cached object afterwards, so the
    # three keys above genuinely coexisted rather than overwriting each other.
    assert await load_transcript_page(directory, limit=4) is tail


@pytest.mark.asyncio
async def test_around_pages_are_keyed_by_window_not_just_by_anchor(tmp_path, monkeypatch):
    """The anchored mode rides the same cache, with its whole request in the key.

    Three loads of one anchor: the identical window is one read and one shared
    object, while a different ``before`` — and a different anchor — are misses.
    A key that carried only the id would serve the first window under the second
    request, and the served page would look perfectly plausible; the reader is
    counted so a cache that simply stored nothing fails the identity leg too.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c", "d", "e"])
    reads = 0
    real = page_cache_module.read_transcript_page

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(page_cache_module, "read_transcript_page", counting)

    first = await load_transcript_page(directory, around_id="c", before=1, after=1)
    again = await load_transcript_page(directory, around_id="c", before=1, after=1)
    assert _ids(first) == ["b", "c", "d"]
    assert again is first, "the identical window must be a cache hit"
    assert reads == 1, "the identical window must not be read twice"

    wider = await load_transcript_page(directory, around_id="c", before=2, after=1)
    assert _ids(wider) == ["a", "b", "c", "d"]
    assert reads == 2, "a different before is a different page, never the first served twice"

    other = await load_transcript_page(directory, around_id="d", before=1, after=1)
    assert _ids(other) == ["c", "d", "e"]
    assert reads == 3
    assert first.has_newer is True and other.has_newer is False


@pytest.mark.asyncio
async def test_two_concurrent_around_loads_issue_one_read(tmp_path, monkeypatch):
    """Single-flight for the anchored key: a far jump is a burst of one."""
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c"])
    reads = 0
    entered, release = threading.Event(), threading.Event()
    real = page_cache_module.read_transcript_page

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        entered.set()
        if not release.wait(_BACKSTOP_S):
            raise AssertionError("the test never released the parked read")
        return real(*args, **kwargs)

    monkeypatch.setattr(page_cache_module, "read_transcript_page", counting)

    first = asyncio.create_task(load_transcript_page(directory, around_id="b", before=2, after=2))
    assert await asyncio.to_thread(entered.wait, _BACKSTOP_S), "the read never started"
    second = asyncio.create_task(load_transcript_page(directory, around_id="b", before=2, after=2))
    for _ in range(_JOIN_TURNS):
        await asyncio.sleep(0)
    release.set()
    leader, follower = await asyncio.wait_for(asyncio.gather(first, second), _BACKSTOP_S)

    assert reads == 1, "the follower started its own read of the same bytes"
    assert leader is follower
    assert _ids(leader) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_an_append_is_a_miss_and_never_serves_a_stale_tail(tmp_path):
    """Size in the key, driven by the append the operator actually makes."""
    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b"])
    assert _ids(await load_transcript_page(directory, limit=10)) == ["a", "b"]

    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            TranscriptEntry("c", 9.0, ENTRY_MESSAGE, {"role": "user", "content": "c"}).to_json()
            + "\n"
        )

    appended = await load_transcript_page(directory, limit=10)

    assert _ids(appended) == ["a", "b", "c"], "the append was served a stale page"
    assert page_cache().misses == 2


@pytest.mark.asyncio
async def test_a_same_size_replacement_serves_the_new_content(tmp_path):
    """The ``compact_file`` shape: a different inode behind an identical length.

    This is the case a key of ``(size, cursors)`` alone — or a per-``Transcript``
    generation counter — cannot see, and it is the reason the key carries
    ``st_ino``: ``compact_file`` writes a temp file and ``os.replace``s it, so
    every byte of the file can change while its length does not.
    """
    directory = tmp_path / "sess"
    path = _journal(directory, ["old1", "old2"])
    assert _ids(await load_transcript_page(directory, limit=10)) == ["old1", "old2"]

    replacement = tmp_path / "replacement"
    _journal(replacement, ["new1", "new2"])
    assert (
        replacement / TRANSCRIPT_FILENAME
    ).stat().st_size == path.stat().st_size, "the fixture must be same-size, or this proves nothing"
    os.replace(replacement / TRANSCRIPT_FILENAME, path)

    assert _ids(await load_transcript_page(directory, limit=10)) == ["new1", "new2"]


@pytest.mark.asyncio
async def test_a_rollback_to_a_cached_size_keeps_bytes_but_refreshes_the_witness(tmp_path):
    """A rollback restores bodies but not necessarily their read-time witness.

    The key still includes size (preserve_mtime appends must invalidate), AND
    now mtime so equal-size rewrites cannot attach old bodies to new index facts.
    A truncate rollback therefore reacquires the same content with a fresh
    witness; body equality is not proof the previous witness is current.
    """
    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b"])
    original = path.stat().st_size
    first = await load_transcript_page(directory, limit=10)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            TranscriptEntry("c", 9.0, ENTRY_MESSAGE, {"role": "user", "content": "c"}).to_json()
            + "\n"
        )
    assert _ids(await load_transcript_page(directory, limit=10)) == ["a", "b", "c"]

    os.truncate(path, original)
    stamp = path.stat()
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    restored = await load_transcript_page(directory, limit=10)

    assert _ids(restored) == _ids(read_transcript_page(directory, limit=10)) == ["a", "b"]
    assert restored is not first
    assert restored.source_signature == (path.stat().st_ino, original, path.stat().st_mtime)


@pytest.mark.asyncio
async def test_two_concurrent_loads_issue_one_read(tmp_path, monkeypatch):
    """Single-flight, with the read parked so the follower must join it.

    Without the shared task both callers read the same bytes, and on a 261 MB
    conversation their two parses contend with the loop through the GIL — which
    is what makes the duplicate more than wasted work. The leader is parked
    INSIDE the read, so the follower has nothing to race against: it either joins
    the flight or starts a second read, and the count says which.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b", "c"])
    reads = 0
    entered, release = threading.Event(), threading.Event()
    real = page_cache_module.read_transcript_page

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        entered.set()
        if not release.wait(_BACKSTOP_S):
            raise AssertionError("the test never released the parked read")
        return real(*args, **kwargs)

    monkeypatch.setattr(page_cache_module, "read_transcript_page", counting)

    first = asyncio.create_task(load_transcript_page(directory, limit=10))
    assert await asyncio.to_thread(entered.wait, _BACKSTOP_S), "the read never started"
    second = asyncio.create_task(load_transcript_page(directory, limit=10))
    for _ in range(_JOIN_TURNS):
        await asyncio.sleep(0)
    release.set()
    leader, follower = await asyncio.wait_for(asyncio.gather(first, second), _BACKSTOP_S)

    assert reads == 1, "the follower started its own read of the same bytes"
    assert leader is follower
    assert _ids(leader) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_a_follower_after_an_append_does_not_share_the_stale_read(tmp_path, monkeypatch):
    """A shared read is keyed on the file, so a write during it is not shared.

    The reader is parked across an append: the flight's read answers from the
    file as it was, and its publication is therefore refused (the post-read stat
    moved), so the next request decodes the file that is now there. A cache that
    published anyway would serve rows the journal no longer ends with — and
    nothing about the served page would look wrong.
    """
    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b"])
    entered, release = threading.Event(), threading.Event()
    real = page_cache_module.read_transcript_page

    def parked(*args: Any, **kwargs: Any) -> Any:
        page = real(*args, **kwargs)
        entered.set()
        if not release.wait(_BACKSTOP_S):
            raise AssertionError("the test never released the parked read")
        return page

    monkeypatch.setattr(page_cache_module, "read_transcript_page", parked)

    inflight = asyncio.create_task(load_transcript_page(directory, limit=10))
    assert await asyncio.to_thread(entered.wait, _BACKSTOP_S), "the read never ran"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            TranscriptEntry("c", 9.0, ENTRY_MESSAGE, {"role": "user", "content": "c"}).to_json()
            + "\n"
        )
    release.set()
    stale = await asyncio.wait_for(inflight, _BACKSTOP_S)
    assert _ids(stale) == ["a", "b"], "the in-flight read is still an honest answer for its key"

    assert page_cache().entry_count == 0, "a read that spanned the append was published"
    assert _ids(await load_transcript_page(directory, limit=10)) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_a_page_too_large_to_admit_is_a_miss_and_not_an_error(tmp_path, monkeypatch):
    """An over-budget page degrades to today's behaviour: it is simply re-read."""
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b"])
    tiny = TranscriptPageCache(entries=PAGE_CACHE_ENTRIES, byte_budget=1024)
    monkeypatch.setattr(page_cache_module, "_PAGE_CACHE", tiny)

    first = await load_transcript_page(directory, limit=10)
    second = await load_transcript_page(directory, limit=10)

    assert _ids(first) == ["a", "b"] and _ids(second) == ["a", "b"]
    assert tiny.entry_count == 0 and tiny.accounted_bytes == 0
    assert tiny.oversize == 2, "an unadmitted page must be counted, or the bound is silent"
    assert second is not first


@pytest.mark.asyncio
async def test_a_page_larger_than_the_entries_cap_evicts_the_oldest(tmp_path):
    """The LRU bound, at its entry dimension."""
    cache = TranscriptPageCache(entries=2, byte_budget=64 * 1024 * 1024)

    def key(sid: str) -> PageKey:
        return _key(tmp_path / sid, limit=10)

    for name in ("one", "two"):
        _journal(tmp_path / name, ["a"])
        cache.put(key(name), await load_transcript_page(tmp_path / name, limit=10))
    assert cache.entry_count == 2

    _journal(tmp_path / "three", ["a"])
    cache.put(key("three"), await load_transcript_page(tmp_path / "three", limit=10))

    assert cache.entry_count == 2
    assert cache.get(key("one")) is None, "the oldest entry was not the one evicted"
    assert cache.get(key("three")) is not None


def test_two_sequential_event_loops_can_each_load(tmp_path):
    """The façade is loop-owned, and nothing about it may outlive a loop.

    ``tests/unit/tui/*`` create and tear down loops inside one process, so a
    flight entry awaited from a different loop would raise ``RuntimeError`` on an
    arbitrary subset of runs rather than fail honestly (design risk 5).
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b"])

    first = asyncio.run(load_transcript_page(directory, limit=10))
    second = asyncio.run(load_transcript_page(directory, limit=10))

    assert _ids(first) == ["a", "b"] and _ids(second) == ["a", "b"]


def test_a_flight_orphaned_by_a_closed_loop_is_treated_as_absent(tmp_path):
    """The loop tag, driven in the direction that FAILS.

    A flight that outlives its loop is exactly what a torn-down test loop leaves
    behind, and awaiting it would be the intermittent ``RuntimeError`` the tag
    exists to remove. Planted rather than provoked: the entry is created on a loop
    that then closes with the task still pending, which is the state the check has
    to read as absent.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a", "b"])
    key = _key(directory, limit=10)

    async def orphan() -> None:
        async def never() -> None:
            await asyncio.Event().wait()

        # ``cast`` because a deliberately PLANTED entry is not a real transcript
        # read: the point is the map's loop tag, not the task's result type.
        page_cache_module._FLIGHTS[key] = (
            asyncio.get_running_loop(),
            cast("Any", asyncio.create_task(never())),
        )

    asyncio.run(orphan())
    assert key in page_cache_module._FLIGHTS, "the fixture did not plant a flight"

    page = asyncio.run(load_transcript_page(directory, limit=10))

    assert _ids(page) == ["a", "b"]


@pytest.mark.asyncio
async def test_invalidate_drops_one_session_and_leaves_the_others(tmp_path):
    """A session that is gone must not keep its pages until the LRU turns over."""
    _journal(tmp_path / "one", ["a"])
    _journal(tmp_path / "two", ["b"])
    await load_transcript_page(tmp_path / "one", limit=10)
    await load_transcript_page(tmp_path / "two", limit=10)
    assert page_cache().entry_count == 2

    page_cache().invalidate(tmp_path / "one")

    assert page_cache().entry_count == 1
    assert page_cache().get(_key(tmp_path / "two", limit=10)) is not None
    assert page_cache().get(_key(tmp_path / "one", limit=10)) is None


@pytest.mark.asyncio
async def test_the_facade_keeps_the_readers_preconditions(tmp_path):
    """One validator, so the sync reader and the façade cannot drift apart.

    The ORDER matters as much as the set: the desktop route distinguishes these
    by TYPE — ``history`` catches ``FileNotFoundError`` and reconciles, while a
    request carrying both cursors is a programming error its tests pin — so a
    façade that checked the file first would change what a client observes.
    """
    directory = tmp_path / "sess"
    _journal(directory, ["a"])

    with pytest.raises(
        ValueError, match="choose at most one of before_id, through_id or around_id"
    ):
        await load_transcript_page(directory, before_id="a", through_id="b")
    with pytest.raises(ValueError, match="limit must be at least 1"):
        await load_transcript_page(directory, limit=0)
    with pytest.raises(FileNotFoundError):
        await load_transcript_page(tmp_path / "absent")
    # Wrong twice: the programming error wins, exactly as it does in the reader.
    with pytest.raises(
        ValueError, match="choose at most one of before_id, through_id or around_id"
    ):
        await load_transcript_page(tmp_path / "absent", before_id="a", through_id="b")


def test_retained_bytes_sees_dataclass_payloads(tmp_path):
    """The instrument check, and it is written to fail against a wrong walker.

    ``TranscriptPage`` and ``TranscriptEntry`` are plain dataclasses, so a walk
    that descends only into pydantic models and containers stops AT the page: a
    400 KB page would be accounted as a few dozen bytes, the byte bound would be
    inert, and the process-wide cache would be unbounded on a long-lived server.
    Asserted as "the figure exceeds the page's own serialized size" because a
    dead instrument returns a READING, not an error (AGENTS.md §Timing).
    """
    directory = tmp_path / "sess"
    directory.mkdir()
    (directory / TRANSCRIPT_FILENAME).write_text(
        TranscriptEntry(
            "big",
            1.0,
            ENTRY_MESSAGE,
            {"role": "user", "content": "x" * 400_000},
        ).to_json()
        + "\n",
        encoding="utf-8",
    )
    page = read_transcript_page(directory, limit=10)
    serialized = len(page.entries[0].to_json())

    accounted = retained_bytes((_key(directory), page), 64 * 1024 * 1024)

    assert accounted is not None and accounted > serialized, (
        "the walker cannot see the page's rows: accounted "
        f"{accounted} against {serialized} serialized bytes"
    )
    # And the bound is enforced at that same figure, not at the page object's.
    assert retained_bytes((_key(directory), page), serialized) is None


@pytest.mark.asyncio
async def test_the_byte_budget_admits_a_page_the_size_of_a_real_conversation(tmp_path):
    """The calibration test. It exists because the calibration was wrong once.

    The budget is in ACCOUNTED bytes while every page size anyone quotes is a
    serialized one, and the instrument charges more — measured 1.7-2.7x over six
    real conversations. Sized from the serialized figures alone the cache admitted
    NOTHING for an ordinary conversation: the benchmark's own oversize tally
    counted two refused pages on a 9 MB session whose 100-row page accounts
    4.6 MiB, so the "bounded cache" was a bound on an empty one.

    The fixture therefore asserts its OWN discriminating band — accounted, over
    the old budget and under this one — because a calibration test whose fixture
    drifted below the old bound would pass for the wrong reason and say nothing.
    The page it builds is between the ordinary (2.0-5.4 MiB accounted) and the
    enormous (84 MiB) sizes measured on the operator's store.
    """
    directory = tmp_path / "sess"
    directory.mkdir()
    filler = "y" * 45_000
    (directory / TRANSCRIPT_FILENAME).write_text(
        "".join(
            TranscriptEntry(
                f"r{index}",
                float(index),
                ENTRY_MESSAGE,
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": filler}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
                },
            ).to_json()
            + "\n"
            for index in range(100)
        ),
        encoding="utf-8",
    )
    page = read_transcript_page(directory, limit=100)
    accounted = retained_bytes((_key(directory, limit=100), page), 1 << 40)

    assert accounted is not None
    assert 4 * 1024 * 1024 < accounted < 24 * 1024 * 1024, (
        f"the fixture must sit between the old 4 MiB budget and this one; "
        f"accounted {accounted} bytes"
    )
    await load_transcript_page(directory, limit=100)

    assert page_cache().oversize == 0, "a page the size of a real one was refused"
    assert page_cache().entry_count == 1


# ---------------------------------------------------------------------------
# conversation-first-paint R5(i): the sizing walk is cheaper, never different.
# ---------------------------------------------------------------------------


def _reference_retained_bytes(value: object, limit: int) -> int | None:
    """The walk as it stood before R5, kept verbatim as the oracle: the fast
    walk must give the same figure and the same over-limit answer, because the
    byte budget and every calibration comment are stated in THIS figure."""
    import sys
    from dataclasses import is_dataclass

    from pydantic import BaseModel

    pending = [value]
    seen: set[int] = set()
    total = 0
    while pending:
        item = pending.pop()
        identity = id(item)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(item)
        if total > limit:
            return None
        if isinstance(item, BaseModel):
            pending.extend(
                (
                    item.__dict__,
                    item.__pydantic_fields_set__,
                    item.__pydantic_extra__,
                    item.__pydantic_private__,
                )
            )
        elif is_dataclass(item) and not isinstance(item, type):
            pending.extend(vars(item).values())
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            pending.extend(item)
    return total


def test_retained_bytes_matches_the_reference_walk_on_every_shape(tmp_path):
    """Every branch the walk has, plus shared and subclassed containers: the
    figure and the over-limit cut are the reference's to the byte."""
    from collections import OrderedDict, namedtuple
    from dataclasses import dataclass

    from pydantic import BaseModel

    class Model(BaseModel):
        name: str
        items: list[int]

    @dataclass
    class Box:
        inner: Any
        label: str

    Pair = namedtuple("Pair", "left right")
    shared = {"shared": ["x" * 100, 1.5, None, True]}
    value = (
        Model(name="m", items=[1, 2, 3]),
        Box(inner=shared, label="b"),
        OrderedDict(a=shared, b=Pair(shared, frozenset({1, 2}))),
        [shared, shared, {1, 2, 3}, b"bytes", 10**30, "ü" * 50],
        Model,
    )
    directory = tmp_path / "sess"
    _journal(directory, [f"row-{n}" for n in range(30)])
    page = read_transcript_page(directory, limit=30)
    for subject in (value, (_key(directory, limit=30), page)):
        expected = _reference_retained_bytes(subject, 1 << 40)
        assert expected is not None
        assert retained_bytes(subject, 1 << 40) == expected
        assert retained_bytes(subject, expected) == expected
        assert retained_bytes(subject, expected - 1) is None


@pytest.mark.asyncio
async def test_eviction_keeps_the_accounted_total_inside_the_byte_budget(tmp_path):
    """The byte bound, at its byte dimension: whatever the admission order, the
    resident total never exceeds the budget less the allowance, and it is
    exactly the sum of the resident pages' sizes (no drift from the walk)."""
    pages = []
    for n in range(6):
        directory = tmp_path / f"s{n}"
        _journal(directory, [f"r{n}-{i}-" + "z" * 2000 for i in range(20)])
        key = _key(directory, limit=20)
        pages.append((key, await load_transcript_page(directory, limit=20)))
    one = retained_bytes(pages[0], 1 << 40)
    assert one is not None
    budget = int(one * 2.5) + page_cache_module._PAGE_CACHE_ALLOWANCE
    cache = TranscriptPageCache(entries=PAGE_CACHE_ENTRIES, byte_budget=budget)
    for key, page in pages:
        cache.put(key, page)
        assert cache.accounted_bytes <= budget - page_cache_module._PAGE_CACHE_ALLOWANCE
        resident = [(k, p) for k, p in pages if cache.get(k) is p]
        assert cache.accounted_bytes == sum(retained_bytes(e, 1 << 40) or 0 for e in resident)
    assert cache.entry_count == 2, "the budget admits two of these pages, never three"


# ---------------------------------------------------------------------------
# Tail-page reuse across appends
# ---------------------------------------------------------------------------


def _append_rows(path: Path, entries: list[TranscriptEntry]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(entry.to_json() + "\n")


def _message_entry(row_id: str, index: int) -> TranscriptEntry:
    return TranscriptEntry(row_id, float(index), ENTRY_MESSAGE, {"role": "user", "content": row_id})


def _refuse_full_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a tail page after an append re-decoded the journal")

    monkeypatch.setattr(page_cache_module, "read_transcript_page", forbidden)


@pytest.mark.asyncio
async def test_a_tail_page_extends_across_an_append_without_a_full_read(tmp_path, monkeypatch):
    """The append-every-durable-row path: reuse the cached rows, decode only what grew."""
    directory = tmp_path / "sess"
    path = _journal(directory, [f"r{i:02d}" for i in range(12)])
    first = await load_transcript_page(directory, limit=5)
    assert _ids(first) == ["r07", "r08", "r09", "r10", "r11"]
    assert page_cache()._anchors, "the cached tail page must carry a verified anchor"

    _append_rows(path, [_message_entry(f"r{i:02d}", i) for i in range(12, 14)])
    _refuse_full_reads(monkeypatch)
    extended = await load_transcript_page(directory, limit=5)
    monkeypatch.undo()

    fresh = read_transcript_page(directory, limit=5)
    assert _ids(extended) == _ids(fresh) == ["r09", "r10", "r11", "r12", "r13"]
    assert extended.has_more is fresh.has_more is True
    assert [entry.to_json() for entry in extended.entries] == [
        entry.to_json() for entry in fresh.entries
    ]
    assert extended.source_signature == fresh.source_signature
    assert extended.source_is_plain is True


@pytest.mark.asyncio
async def test_tail_extension_fills_from_the_cached_rows_or_the_new_ones(tmp_path, monkeypatch):
    """Short appends borrow older cached rows; long appends return only the new tail."""
    small = tmp_path / "small"
    small_journal = _journal(small, ["a", "b"])
    first = await load_transcript_page(small, limit=5)
    assert _ids(first) == ["a", "b"] and first.has_more is False
    _append_rows(small_journal, [_message_entry("c", 3)])
    _refuse_full_reads(monkeypatch)
    grown = await load_transcript_page(small, limit=5)
    monkeypatch.undo()
    fresh_small = read_transcript_page(small, limit=5)
    assert _ids(grown) == _ids(fresh_small) == ["a", "b", "c"]
    assert grown.has_more is fresh_small.has_more is False

    big = tmp_path / "big"
    big_journal = _journal(big, ["o0", "o1", "o2", "o3"])
    await load_transcript_page(big, limit=3)
    _append_rows(big_journal, [_message_entry(f"n{i}", i) for i in range(5)])
    _refuse_full_reads(monkeypatch)
    extended = await load_transcript_page(big, limit=3)
    monkeypatch.undo()
    fresh_big = read_transcript_page(big, limit=3)
    assert _ids(extended) == _ids(fresh_big) == ["n2", "n3", "n4"]
    assert extended.has_more is fresh_big.has_more is True


@pytest.mark.asyncio
async def test_tail_extension_respects_visible_only(tmp_path, monkeypatch):
    directory = tmp_path / "sess"
    path = _journal(directory, ["v1", "v2", "v3"])
    first = await load_transcript_page(directory, limit=2, visible_only=True)
    assert _ids(first) == ["v2", "v3"]
    hidden = TranscriptEntry(
        "h1", 9.0, ENTRY_MESSAGE, {"role": "tool", "tool_name": "patience", "content": []}
    )
    _append_rows(path, [hidden, _message_entry("v4", 4)])
    _refuse_full_reads(monkeypatch)
    extended = await load_transcript_page(directory, limit=2, visible_only=True)
    monkeypatch.undo()
    fresh = read_transcript_page(directory, limit=2, visible_only=True)
    assert _ids(extended) == _ids(fresh) == ["v3", "v4"]
    assert extended.has_more is fresh.has_more is True


@pytest.mark.asyncio
async def test_cursor_pages_after_an_append_are_unchanged(tmp_path):
    """Only the tail extends: before_id/through_id pages still go through the reader."""
    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b", "c", "d"])
    await load_transcript_page(directory, limit=2)
    before = await load_transcript_page(directory, before_id="c", limit=2)
    assert _ids(before) == ["a", "b"]
    _append_rows(path, [_message_entry("e", 5)])
    for kwargs in (
        {"before_id": "c", "limit": 2},
        {"before_id": "d", "limit": 2},
        {"through_id": "b", "limit": 2},
    ):
        cached = await load_transcript_page(directory, **kwargs)
        fresh = read_transcript_page(directory, **kwargs)
        assert _ids(cached) == _ids(fresh)
        assert cached.has_more == fresh.has_more
        assert cached.reconciled == fresh.reconciled


def test_extend_refuses_a_rewritten_suffix_and_a_replacement(tmp_path):
    from local_operator.session.transcript import (
        extend_cached_tail_page,
        tail_anchor_for_page,
    )

    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b", "c"])
    page = read_transcript_page(directory, limit=2)
    anchor = tail_anchor_for_page(directory, page)
    assert anchor is not None
    assert anchor.suffix_start > 0 and anchor.size == path.stat().st_size

    # A same-inode rewrite of a row inside the suffix changes the digest.
    path.write_text(path.read_text(encoding="utf-8").replace('"b"', '"B"'), encoding="utf-8")
    _append_rows(path, [_message_entry("d", 4)])
    assert (
        extend_cached_tail_page(
            directory, previous=page, anchor=anchor, inode=path.stat().st_ino, limit=2
        )
        is None
    )


@pytest.mark.asyncio
async def test_tail_extension_falls_back_after_replacement(tmp_path):
    directory = tmp_path / "sess"
    path = _journal(directory, ["a", "b", "c"])
    await load_transcript_page(directory, limit=2)
    replacement = tmp_path / "replacement"
    _journal(replacement, ["x", "y"])
    _append_rows(replacement / TRANSCRIPT_FILENAME, [_message_entry("z", 9)])
    os.replace(replacement / TRANSCRIPT_FILENAME, path)
    page = await load_transcript_page(directory, limit=2)
    fresh = read_transcript_page(directory, limit=2)
    assert _ids(page) == _ids(fresh) == ["y", "z"]
    assert page.source_signature == fresh.source_signature


@pytest.mark.asyncio
async def test_extension_reanchors_so_the_anchor_suffix_stays_bounded(tmp_path):
    """A long append chain must not keep growing the verified suffix.

    Keeping the ORIGINAL suffix_start along a chain made every extension read and
    hash every byte appended since the page was first cached (measured: 1 MB
    after one append growing to 3.7 MB after 300, slower than the full read it
    replaced). Each extension now re-anchors to the oldest row the new page keeps.
    """
    directory = tmp_path / "sess"
    path = _journal(directory, [f"r{i:03d}" for i in range(10)])
    page = await load_transcript_page(directory, limit=5)
    anchor = page_cache()._anchors.get(_key(directory, limit=5))
    assert anchor is not None
    widths = [anchor.size - anchor.suffix_start]

    payload = "x" * 400
    row = TranscriptEntry("r010", 10.0, ENTRY_MESSAGE, {"role": "user", "content": payload})
    row_bytes = len(row.to_json()) + 1
    for n in range(10, 60):
        _append_rows(
            path,
            [
                TranscriptEntry(
                    f"r{n:03d}", float(n), ENTRY_MESSAGE, {"role": "user", "content": payload}
                )
            ],
        )
        page = await load_transcript_page(directory, limit=5)
        anchor = page_cache()._anchors.get(_key(directory, limit=5))
        assert anchor is not None
        widths.append(anchor.size - anchor.suffix_start)

    # The suffix tracks the page window (5 rows + the oldest row's span), never
    # the whole appended history.
    assert max(widths) <= 6 * row_bytes, widths
    assert _ids(page) == [f"r{n:03d}" for n in range(55, 60)]
    fresh = read_transcript_page(directory, limit=5)
    assert _ids(page) == _ids(fresh)
    assert page.has_more == fresh.has_more
    assert anchor.size == path.stat().st_size
