"""The sidebar's durable pinned-session list.

Two properties carry this module. The first is that a pin SURVIVES — it is the
only thing the sidebar ranks by that is not live state, so a torn or half-written
file costs the user a deliberate choice rather than a cache. The second is that
it never costs them anything else: a pin is recorded immediately after a keypress
the user has already been given feedback for, so every failure mode here —
unreadable file, unwritable directory, a pin to a session that has since been
deleted — degrades to "no pins" instead of raising into the TUI.

Everything runs against a real temporary filesystem rather than mocks, for the
reason ``test_move_targets.py`` does: these functions exist to answer questions
about files, and a mocked filesystem would assert that the code calls what it
calls rather than that it gives right answers.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

import local_operator.tui.sidebar_pins as pins_module
from local_operator.tui.sidebar_pins import (
    PINS_FILE,
    PINS_LIMIT,
    SOURCE_BOOTSTRAP,
    UNPINNED_FILE,
    _write_pins,
    explicitly_unpinned,
    read_pins,
    set_pin,
    toggle_pin,
)


def _session(config: Path, session_id: str) -> Path:
    """A session directory, so the read-path prune keeps this id."""
    directory = config / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_an_absent_file_reads_as_no_pins(tmp_path: Path) -> None:
    """Reading must not be a write: a sidebar that has never pinned anything
    should leave no trace in the config directory."""
    assert read_pins(tmp_path) == []
    assert not (tmp_path / PINS_FILE).exists()


def test_a_pin_round_trips(tmp_path: Path) -> None:
    _session(tmp_path, "aaaaaaaaaaaa")
    assert toggle_pin(tmp_path, "aaaaaaaaaaaa") is True
    assert read_pins(tmp_path) == ["aaaaaaaaaaaa"]


def test_a_second_toggle_unpins(tmp_path: Path) -> None:
    """One chord is both verbs, so the return value is the NEW state."""
    _session(tmp_path, "aaaaaaaaaaaa")
    toggle_pin(tmp_path, "aaaaaaaaaaaa")
    assert toggle_pin(tmp_path, "aaaaaaaaaaaa") is False
    assert read_pins(tmp_path) == []


def test_the_newest_pin_leads(tmp_path: Path) -> None:
    for session_id in ("a" * 12, "b" * 12, "c" * 12):
        _session(tmp_path, session_id)
        toggle_pin(tmp_path, session_id)
    assert read_pins(tmp_path) == ["c" * 12, "b" * 12, "a" * 12]


def test_repinning_moves_it_to_the_front(tmp_path: Path) -> None:
    """Unpin then repin is how a user promotes an old pin, and the list is
    newest-first, so the repinned id must lead rather than return to its slot."""
    for session_id in ("a" * 12, "b" * 12):
        _session(tmp_path, session_id)
        toggle_pin(tmp_path, session_id)
    toggle_pin(tmp_path, "a" * 12)
    toggle_pin(tmp_path, "a" * 12)
    assert read_pins(tmp_path) == ["a" * 12, "b" * 12]


def test_the_cap_holds(tmp_path: Path) -> None:
    """The OLDEST pins are what a full list drops, never the newest."""
    for index in range(PINS_LIMIT + 10):
        session_id = f"{index:012x}"
        _session(tmp_path, session_id)
        toggle_pin(tmp_path, session_id)
    pins = read_pins(tmp_path)
    assert len(pins) == PINS_LIMIT
    assert pins[0] == f"{PINS_LIMIT + 9:012x}"
    assert f"{0:012x}" not in pins


@pytest.mark.parametrize("body", ["not json", '{"pins": []}'])
def test_a_corrupt_file_degrades_to_no_pins(tmp_path: Path, body: str) -> None:
    """Best-effort by contract: the sidebar ranks perfectly well without pins,
    so an unreadable file must never be the thing that costs the user the list."""
    (tmp_path / PINS_FILE).write_text(body)
    assert read_pins(tmp_path) == []


def test_non_string_members_are_dropped(tmp_path: Path) -> None:
    _session(tmp_path, "abc123abc123")
    (tmp_path / PINS_FILE).write_text(json.dumps([1, None, "abc123abc123", ""]))
    assert read_pins(tmp_path) == ["abc123abc123"]


def test_a_pin_to_a_deleted_session_is_pruned_at_read(tmp_path: Path) -> None:
    """Pruning on the READ path is what keeps this module free of any
    coordination with ``session/cleanup.py``: deletion needs to know nothing
    about pins, and a pin to a cleaned-up session renders as nothing rather
    than as a broken row."""
    _session(tmp_path, "a" * 12)
    toggle_pin(tmp_path, "a" * 12)
    toggle_pin(tmp_path, "b" * 12)
    assert read_pins(tmp_path) == ["a" * 12]


def test_an_id_bearing_a_path_separator_is_rejected(tmp_path: Path) -> None:
    """A pin is a session id — ONE bare directory name — and the check runs
    BEFORE the store-prune, because the prune is what would follow the escape:
    it joins the id onto ``sessions/``, and ``sessions / "/tmp"`` IS ``/tmp``
    while ``../agents`` climbs out of the store entirely. ``..`` is rejected
    too, and would otherwise survive both halves — ``Path("..").name`` is
    ``".."`` and ``sessions/..`` is a real directory.

    Defence in depth rather than a live bug: nothing renders from a bogus
    entry today, since ``load_catalog`` hydrates none of them. This keeps the
    house rule — discovery metadata cannot redirect a read outside
    ``sessions/`` — true of this file as well.
    """
    _session(tmp_path, "real")
    (tmp_path / "agents").mkdir()

    (tmp_path / PINS_FILE).write_text(json.dumps(["../agents", "..", "/tmp"]))
    assert read_pins(tmp_path) == []

    (tmp_path / PINS_FILE).write_text(
        json.dumps(["real", "../agents", "..", ".", "/tmp", "sessions/../../etc", "real/../real"])
    )
    assert read_pins(tmp_path) == ["real"]


def test_the_write_is_atomic(tmp_path: Path) -> None:
    """Same-directory temp then replace. Asserted by proving no temp file
    survives a successful write — a torn read would silently empty the pins."""
    _session(tmp_path, "a" * 12)
    toggle_pin(tmp_path, "a" * 12)
    leftovers = [path.name for path in tmp_path.iterdir() if path.name.startswith(".sidebar-pins-")]
    assert leftovers == []
    assert json.loads((tmp_path / PINS_FILE).read_text()) == ["a" * 12]


def test_a_failing_write_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The keypress has already been acknowledged on screen when this runs."""

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("no space left on device")

    _session(tmp_path, "a" * 12)
    monkeypatch.setattr(os, "replace", boom)
    assert toggle_pin(tmp_path, "a" * 12) is True
    leftovers = [path.name for path in tmp_path.iterdir() if path.name.startswith(".sidebar-pins-")]
    assert leftovers == [], "the temp file must not survive a failed replace"


@pytest.mark.skipif(os.getuid() == 0, reason="root writes to unwritable directories anyway")
def test_an_unwritable_directory_never_raises(tmp_path: Path) -> None:
    config = tmp_path / "readonly"
    config.mkdir()
    config.chmod(0o500)
    try:
        assert toggle_pin(config, "a" * 12) is True
        assert read_pins(config) == []
    finally:
        config.chmod(0o700)


def test_last_writer_wins(tmp_path: Path) -> None:
    """Documents the accepted multi-process behaviour rather than guarding
    against it: two sessions pinning at once means the second write is what the
    file holds. No precedent here takes a cross-process lock for a small index,
    and the atomic replace means a reader sees an older list, never a torn one."""
    for session_id in ("a" * 12, "b" * 12):
        _session(tmp_path, session_id)
    # Both "processes" observed the same empty base state.
    assert read_pins(tmp_path) == []
    toggle_pin(tmp_path, "a" * 12)
    toggle_pin(tmp_path, "b" * 12)
    assert read_pins(tmp_path) == ["b" * 12, "a" * 12]


# --- ``set_pin``: the desired-state verb behind the desktop route -----------------
#
# The two properties below are the whole reason this verb exists beside
# ``toggle_pin``: the HTTP route that calls it can be retried after its response
# is lost, and a retried TOGGLE flips the pin back. So a repeat in the same
# direction must be a NO-OP, not merely an equivalent end state — "does not
# reorder" and "does not rewrite the file" are both load-bearing.


def test_set_pin_pins_an_unpinned_session(tmp_path: Path) -> None:
    _session(tmp_path, "a" * 12)
    assert set_pin(tmp_path, "a" * 12, True) is True
    assert read_pins(tmp_path) == ["a" * 12]


def test_set_pin_unpins_a_pinned_session(tmp_path: Path) -> None:
    _session(tmp_path, "a" * 12)
    set_pin(tmp_path, "a" * 12, True)
    assert set_pin(tmp_path, "a" * 12, False) is False
    assert read_pins(tmp_path) == []


def test_set_pin_false_does_not_toggle_an_unpinned_session(tmp_path: Path) -> None:
    """The direction that separates this from ``toggle_pin``: an unpinned
    session asked to be unpinned must stay unpinned, where a toggle would have
    pinned it."""
    _session(tmp_path, "a" * 12)
    assert set_pin(tmp_path, "a" * 12, False) is False
    assert read_pins(tmp_path) == []


def test_re_pinning_does_not_reorder(tmp_path: Path) -> None:
    """The retry-safety rule, and the assertion a ``toggle_pin``-shaped route
    would fail: pin A, pin B (so the newest leads), then ask for A to be pinned
    again. A retry must not move the row to the head, or a flaky link silently
    rewrites the user's pin order."""
    for session_id in ("a" * 12, "b" * 12):
        _session(tmp_path, session_id)
    set_pin(tmp_path, "a" * 12, True)
    set_pin(tmp_path, "b" * 12, True)
    assert set_pin(tmp_path, "a" * 12, True) is True
    assert read_pins(tmp_path) == ["b" * 12, "a" * 12]


def test_a_repeated_set_pin_writes_nothing(tmp_path: Path) -> None:
    """Byte-identical AND mtime-identical, because "it wrote the same bytes"
    would still be a write: the file is compared by content first so the
    assertion states the useful property, then by ``st_mtime_ns`` because a
    same-content rewrite is exactly what a no-op must not be — and it is also
    what would wake the feed's catalogue probe for nothing."""
    _session(tmp_path, "a" * 12)
    set_pin(tmp_path, "a" * 12, True)
    path = tmp_path / PINS_FILE
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns
    assert set_pin(tmp_path, "a" * 12, True) is True
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime, "a no-op must not rewrite the file"


def test_an_unpin_of_an_unpinned_session_writes_nothing(tmp_path: Path) -> None:
    """No file at all, not an empty one: the store's resting state for "no
    pins" is an absent file, and a no-op must not create it."""
    _session(tmp_path, "a" * 12)
    assert set_pin(tmp_path, "a" * 12, False) is False
    assert not (tmp_path / PINS_FILE).exists()


def test_set_pin_honours_the_cap_and_keeps_the_new_pin(tmp_path: Path) -> None:
    """The cap drops the OLDEST, and a just-added pin is by construction the
    newest, so it must survive — asserted rather than assumed, because the one
    unacceptable failure of the cap is dropping the pin the user just made."""
    for index in range(PINS_LIMIT):
        session_id = f"{index:012x}"
        _session(tmp_path, session_id)
        set_pin(tmp_path, session_id, True)
    _session(tmp_path, "f" * 12)
    assert set_pin(tmp_path, "f" * 12, True) is True
    pins = read_pins(tmp_path)
    assert len(pins) == PINS_LIMIT
    assert pins[0] == "f" * 12
    assert f"{0:012x}" not in pins


def test_the_writer_itself_applies_the_cap(tmp_path: Path) -> None:
    """The CAP, pinned on ``_write_pins`` rather than on the verbs.

    The two cap tests above drive ``toggle_pin`` and ``set_pin``, so they stay
    green if the writer stops capping while both verbs keep their own trim — the
    shape this test exists to make impossible. It is also the test a NEW verb
    needs: the writer is the entry point the module's comment recommends, and an
    over-long list handed to it must come out at ``PINS_LIMIT`` whatever the
    caller believed it had trimmed.

    The file is read RAW rather than through ``read_pins``: that read prunes
    against ``sessions/``, so a capped list of ids with no directories would
    come back empty and the assertion would be about the prune instead of the
    cap.
    """
    entries = [f"{index:012x}" for index in range(PINS_LIMIT + 5)]

    _write_pins(tmp_path, entries)

    assert json.loads((tmp_path / PINS_FILE).read_text()) == entries[:PINS_LIMIT]
    assert len(entries) == PINS_LIMIT + 5, "the caller's own list must not be trimmed in place"


def test_set_pin_unpins_from_anywhere_in_the_list(tmp_path: Path) -> None:
    """Removal is by identity, not by position: a mid-list unpin must leave the
    others in their order."""
    ids = [f"{index:012x}" for index in range(3)]
    for session_id in ids:
        _session(tmp_path, session_id)
        set_pin(tmp_path, session_id, True)
    assert set_pin(tmp_path, ids[1], False) is False
    assert read_pins(tmp_path) == [ids[2], ids[0]]


@pytest.mark.skipif(os.getuid() == 0, reason="root writes to unwritable directories anyway")
def test_a_failing_set_pin_never_raises(tmp_path: Path) -> None:
    """Its caller is a route answering a user who just pressed something, so a
    read-only config directory must cost them the pin and not the request."""
    config = tmp_path / "readonly"
    config.mkdir()
    config.chmod(0o500)
    try:
        assert set_pin(config, "a" * 12, True) is True
        assert read_pins(config) == []
    finally:
        config.chmod(0o700)


# --- the cross-process lock: two writers, one index --------------------------
#
# The measured defect (QA on #2627): Aida's and the Librarian's boot ensures run
# together on a fresh install, both read an empty file, and the later replace
# discards the earlier pin. The injected delay below sits BETWEEN the read and
# the replace, which is exactly the window the lock closes — the same test fails
# deterministically on the unlocked implementation (both threads sleep, both read
# [], the second replace wins) and passes on this one (the peer waits, then reads
# what the winner wrote).


def test_concurrent_set_pins_keep_every_id(tmp_path: Path, monkeypatch) -> None:
    ids = ["a" * 12, "b" * 12]
    for session_id in ids:
        _session(tmp_path, session_id)

    barrier = threading.Barrier(2)
    original_set = pins_module.set_pin
    original_read = pins_module.read_pins

    def synchronized_set(config_dir: Path, session_id: str, pinned: bool) -> bool:
        barrier.wait(timeout=10)
        return original_set(config_dir, session_id, pinned)

    def slow_read(config_dir: Path) -> list[str]:
        time.sleep(0.05)
        return original_read(config_dir)

    monkeypatch.setattr(pins_module, "set_pin", synchronized_set)
    monkeypatch.setattr(pins_module, "read_pins", slow_read)

    results: dict[str, bool] = {}

    def worker(session_id: str) -> None:
        results[session_id] = pins_module.set_pin(tmp_path, session_id, True)

    threads = [threading.Thread(target=worker, args=(session_id,)) for session_id in ids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert not any(thread.is_alive() for thread in threads), "a writer deadlocked"
    assert results == {session_id: True for session_id in ids}
    assert set(read_pins(tmp_path)) == set(ids)


def test_a_human_unpin_is_remembered_and_a_repin_forgets_it(tmp_path: Path) -> None:
    _session(tmp_path, "a" * 12)
    assert set_pin(tmp_path, "a" * 12, True) is True
    assert set_pin(tmp_path, "a" * 12, False) is False
    assert explicitly_unpinned(tmp_path) == {"a" * 12}
    assert set_pin(tmp_path, "a" * 12, True) is True
    assert explicitly_unpinned(tmp_path) == set()


def test_a_bootstrap_reassert_repairs_a_lost_pin_but_refuses_a_marked_id(tmp_path: Path) -> None:
    """A bootstrap pin may repair a lost pin; it may never override a human unpin.

    The refusal happens inside the store's lock (round 2's TOCTOU fix), so the
    marked id stays off and the marker is untouched. A bootstrap pin over an
    UNMARKED id is the repair path and still works.
    """
    _session(tmp_path, "a" * 12)
    _session(tmp_path, "b" * 12)
    assert set_pin(tmp_path, "a" * 12, True, source=SOURCE_BOOTSTRAP) is True
    assert explicitly_unpinned(tmp_path) == set()

    assert set_pin(tmp_path, "b" * 12, False) is False
    assert explicitly_unpinned(tmp_path) == {"b" * 12}
    assert set_pin(tmp_path, "b" * 12, True, source=SOURCE_BOOTSTRAP) is False
    assert "b" * 12 not in read_pins(tmp_path)
    assert explicitly_unpinned(tmp_path) == {"b" * 12}


def test_a_human_unpin_wins_against_a_concurrent_bootstrap_reassert(tmp_path: Path) -> None:
    """The round-2 TOCTOU, driven as two real threads.

    The old shape read the unpin ledger in the CALLER and then pinned in a
    second lock acquisition; a human unpin landing between them left
    ``pinned=True`` with the marker set. Both interleavings of the fixed
    one-lock operation end unpinned, so this asserts the invariant over
    repeated races rather than one lucky schedule.
    """
    import threading

    _session(tmp_path, "a" * 12)
    sid = "a" * 12
    for _ in range(25):
        assert set_pin(tmp_path, sid, True) is True
        assert explicitly_unpinned(tmp_path) == set()
        barrier = threading.Barrier(2)

        def bootstrap_reassert() -> None:
            barrier.wait(timeout=10)
            set_pin(tmp_path, sid, True, source=SOURCE_BOOTSTRAP)

        def human_unpin() -> None:
            barrier.wait(timeout=10)
            set_pin(tmp_path, sid, False)

        first = threading.Thread(target=bootstrap_reassert)
        second = threading.Thread(target=human_unpin)
        first.start()
        second.start()
        first.join(timeout=15)
        second.join(timeout=15)
        assert sid not in read_pins(tmp_path), "a human unpin was overwritten by the reassert"
        assert sid in explicitly_unpinned(tmp_path)


# -- the unpin ledger is not capped -----------------------------------------
#
# ``PINS_LIMIT`` bounds the pin LIST, a UX cap. Applied to the intent ledger it
# turned a full file into silent loss: the write kept the alphabetically-first
# ids, so an id sorting after the cutoff could never be remembered, and the
# Librarian's bootstrap re-pinned a row its owner had removed.

_LATE_ID = "f3cce3edac6a"


def _seed_ledger(config: Path, ids: list[str]) -> None:
    """A ledger file holding ``ids`` in the given order, each with a session dir."""
    for session_id in ids:
        _session(config, session_id)
    (config / UNPINNED_FILE).write_text(json.dumps(ids))


def _ledger_on_disk(config: Path) -> list[str]:
    return json.loads((config / UNPINNED_FILE).read_text())


def _early_ids(count: int) -> list[str]:
    """Ids that all sort before ``_LATE_ID``."""
    return [f"{index:012x}" for index in range(count)]


def test_a_full_ledger_still_remembers_a_late_sorting_unpin(tmp_path: Path) -> None:
    earlier = _early_ids(60)
    assert len(earlier) > PINS_LIMIT and max(earlier) < _LATE_ID
    _seed_ledger(tmp_path, earlier)
    _session(tmp_path, _LATE_ID)

    assert set_pin(tmp_path, _LATE_ID, True) is True
    assert set_pin(tmp_path, _LATE_ID, False) is False

    assert _LATE_ID in explicitly_unpinned(tmp_path)
    assert set(earlier) <= explicitly_unpinned(tmp_path), "an earlier marker was dropped"
    # The boot reassert must now be refused, which is the reported symptom.
    assert set_pin(tmp_path, _LATE_ID, True, source=SOURCE_BOOTSTRAP) is False
    assert _LATE_ID not in read_pins(tmp_path)


def test_a_full_ledger_still_remembers_a_late_sorting_toggle_unpin(tmp_path: Path) -> None:
    earlier = _early_ids(60)
    _seed_ledger(tmp_path, earlier)
    _session(tmp_path, _LATE_ID)

    assert toggle_pin(tmp_path, _LATE_ID) is True
    assert toggle_pin(tmp_path, _LATE_ID) is False

    assert _LATE_ID in explicitly_unpinned(tmp_path)
    assert set(earlier) <= explicitly_unpinned(tmp_path), "an earlier marker was dropped"
    assert set_pin(tmp_path, _LATE_ID, True, source=SOURCE_BOOTSTRAP) is False
    assert _LATE_ID not in read_pins(tmp_path)


def test_the_ledger_is_written_newest_first_not_alphabetically(tmp_path: Path) -> None:
    for session_id in ("bbbbbbbbbbbb", "aaaaaaaaaaaa", "cccccccccccc"):
        _session(tmp_path, session_id)
        assert set_pin(tmp_path, session_id, False) is False

    on_disk = _ledger_on_disk(tmp_path)
    assert on_disk == ["cccccccccccc", "aaaaaaaaaaaa", "bbbbbbbbbbbb"]
    assert on_disk != sorted(on_disk)

    # Clearing one keeps the rest in their order.
    assert set_pin(tmp_path, "aaaaaaaaaaaa", True) is True
    assert _ledger_on_disk(tmp_path) == ["cccccccccccc", "bbbbbbbbbbbb"]


def test_an_existing_alphabetical_ledger_loses_nothing_on_an_unrelated_write(
    tmp_path: Path,
) -> None:
    """No migration: a ledger already past the old cap is read as-is and kept."""
    existing = sorted(_early_ids(60))
    _seed_ledger(tmp_path, existing)
    _session(tmp_path, _LATE_ID)

    assert toggle_pin(tmp_path, _LATE_ID) is True  # a pin clears nothing here
    assert toggle_pin(tmp_path, _LATE_ID) is False  # the unrelated write

    on_disk = _ledger_on_disk(tmp_path)
    assert on_disk == [_LATE_ID, *existing]
    assert len(on_disk) > PINS_LIMIT


def test_the_ledger_is_pruned_against_the_store_not_capped(tmp_path: Path) -> None:
    """The bound is the session store: a marker for a deleted session drops out."""
    earlier = _early_ids(60)
    _seed_ledger(tmp_path, earlier)
    import shutil

    shutil.rmtree(tmp_path / "sessions" / earlier[0])
    _session(tmp_path, _LATE_ID)

    assert set_pin(tmp_path, _LATE_ID, False) is False

    assert _ledger_on_disk(tmp_path) == [_LATE_ID, *earlier[1:]]


# -- the strict reader the cleanup pass uses --------------------------------
#
# ``read_pins`` degrades every failure to ``[]`` because a sidebar ranks fine
# without pins. Retention cannot take that answer: "unreadable" read as "nothing
# is pinned" would reap exactly what the operator pinned.


def test_load_pin_ids_separates_absent_from_unreadable(tmp_path: Path) -> None:
    from local_operator.tui.sidebar_pins import PINS_FILE, load_pin_ids, read_pins

    assert load_pin_ids(tmp_path) == []  # never pinned anything
    (tmp_path / PINS_FILE).write_text('["a", 3, "b"]')
    assert load_pin_ids(tmp_path) == ["a", "b"]  # not pruned, non-strings skipped
    for bad in ("{truncated", '{"a": 1}', '"a"'):
        (tmp_path / PINS_FILE).write_text(bad)
        with pytest.raises((OSError, ValueError)):
            load_pin_ids(tmp_path)
        assert read_pins(tmp_path) == []  # the lenient reader is unchanged
