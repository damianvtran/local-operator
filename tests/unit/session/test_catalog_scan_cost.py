"""The sidebar catalog poll's cost, and the contract that cost may not buy.

The sidebar re-runs ``load_catalog`` every 2 seconds while it is open. That
scan asked "when was this last active" — two stats — for every directory in
the store before asking the far more selective question "is this session even
user-visible", and it located an unrelated marker file with a ``glob`` whose
wildcard is a directory component, which opens and enumerates every session
directory. On the reporting machine (1,946 directories, 92% of them subagent
sessions the picker never lists) one poll issued 9,773 syscalls and cost
126 ms, permanently, per TUI process.

The first fix (#867) reordered the two gates, which improved the CONSTANT —
~5.8 to ~2.2 syscalls per directory — while leaving the poll
``O(every session directory ever created)``: two unconditional per-directory
stats remained, the origin marker in the scan and the desktop marker in
``load_catalog``.

The second fix removed the scaling for the population that dominates a real
store. A directory already known to be hidden is now skipped whole, for ZERO
syscalls, because both facts that decision needs — the name and the inode —
come free from the ``readdir`` batch ``scandir`` already paid for. Per-directory
cost is therefore **O(user sessions + directories that are neither listed nor
cached-hidden)**: measured flat at 266 syscalls per poll while the store grew
from 100 to 8,000 directories with users held at 50, against 366 -> 16,166
before.

That middle term is not a rounding error and is stated rather than elided. A
directory with neither an origin marker nor any activity is in neither the
listing nor the hidden set, so it never arms the skip and pays ~4 syscalls per
poll forever while never being listable — 266 / 2,266 / 8,266 / 32,266 over
0 / 500 / 2,000 / 8,000 of them with both other populations fixed
(``bench_catalog_scan.py unmarked-axis``; agent review round 1, R1 measured the
same 4.0 slope on a counter with a different constant). "Tracks the user's own
sessions" is true of the hidden population
and false of this one, and
``test_the_cost_is_linear_in_directories_that_are_neither_listed_nor_hidden``
pins the limit so it cannot quietly detach from the claim again.

What remains O(total entries) is the single batched ``scandir`` — the poll
still touches the store, it just stops stat-ing it — and the verdict cache's
own parse (704 KB / 5.6 ms at 7,950 markers). Those and the never-active
population are the dominant remaining terms.

Neither fix is allowed to buy that with a different answer: no second source of
truth, and above all **no second ranking clock**. These tests pin both halves —
that the listing is byte-identical, and that the cost model is the new one —
because the failure mode of getting the first wrong is the retention policy
deleting rows the picker is still showing, and the failure mode of getting the
skip wrong is a real session invisible in the picker forever.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

import local_operator.session.catalog as session_catalog
import local_operator.session.retention as retention
from local_operator.asks.visibility import lapsed_visible_ms
from local_operator.resume import _recent_sessions_with_origin
from local_operator.session.catalog import CatalogueScope, catalogue_page, load_catalog
from local_operator.session.creation import ensure_session_created_at
from local_operator.session.retention import session_activity, session_activity_path


def _session(
    root: Path,
    session_id: str,
    *,
    transcript: str | None = "{}\n",
    inbox: str | None = None,
    origin: str | None = None,
    stamp: float | None = None,
    created: float | None = None,
) -> Path:
    """One session directory in whichever awkward shape a test needs.

    ``created`` PINS ``created_at`` through the store's own writer, and any test
    that asserts an ORDER must pass it. ``session_created_at`` reads the stored
    sidecar first and falls back to ``st_birthtime``, which macOS has and Linux
    does not — measured, not assumed: with the birthtime fallback removed (which
    is CI's filesystem), the ranking of these fixtures collapses to the id
    tie-break and order-dependent assertions pass locally and fail in CI. A
    sidecar makes the order the same number on every platform.
    """
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    if created is not None:
        ensure_session_created_at(directory, created)
    if transcript is not None:
        (directory / "transcript.jsonl").write_text(transcript, encoding="utf-8")
    if inbox is not None:
        (directory / "inbox.jsonl").write_text(inbox, encoding="utf-8")
    if origin is not None:
        (directory / "origin.json").write_text(json.dumps({"origin": origin}), encoding="utf-8")
    if stamp is not None:
        for name in ("transcript.jsonl", "inbox.jsonl"):
            if (directory / name).exists():
                os.utime(directory / name, (stamp, stamp))
    return directory


#: The module that DEFINES "the page" for provenance purposes. A store
#: resolution counts as the page's when catalogue code is in the synchronous
#: corridor above it -- not when the *nearest* product frame happens to be this
#: module, which would drop work the page asked a helper in another module to do.
CATALOG_MODULE = "local_operator/session/catalog.py"


def _is_page_work() -> bool:
    """Was this call issued by the catalogue, or did it merely run during it?

    PROVENANCE BY CORRIDOR, walked up from the call: reaching catalogue code
    means the page asked for this work, whether directly or through a helper in
    another module. That is the whole point -- ``catalogue_page -> helper ->
    resolve`` is the page's work and must be counted, because a helper is exactly
    where a second resolution could hide.

    THE FINALISER BOUNDARY IS EXPLICIT AND NARROW. Reaching a ``__del__`` before
    catalogue code means the COLLECTOR initiated this, not the page:
    ``compression.release_writer_from_finaliser`` resolves a session directory
    from ``Transcript.__del__``, and that can run on this thread inside a page
    call. Work is therefore excluded only when the collector boundary is nearer
    than the catalogue. Catalogue code that explicitly drops an object has still
    handed the work to a finaliser, so that is excluded too, by the same rule.

    WHAT IS NOT RECOGNISED, stated rather than implied: ``__del__`` is the only
    collector entry point this test can identify by shape. A weakref callback or
    a queued callback is an ordinary frame, so a store resolution issued from one
    while the page is on the stack would be counted. No such producer is known on
    the catalogue path; the known ones are this finaliser and import machinery,
    and both are handled here (import machinery resolves non-store paths, which
    the path scope drops).
    """
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if code.co_name == "__del__":
            return False
        if code.co_filename.replace(os.sep, "/").endswith(CATALOG_MODULE):
            return True
        frame = frame.f_back
    return False


def _counting(
    names: tuple[str, ...] = ("stat", "lstat", "scandir"),
    *,
    within: Path | None = None,
    page: bool = False,
) -> Any:
    """Count ``os`` filesystem calls made inside the context, on THIS thread.

    Thread-scoped rather than process-scoped, and that is a MEASUREMENT fix
    rather than a loosening: the scan is synchronous, so every call the
    algorithm makes is made on the thread that runs the measurement, while a
    CI worker process also hosts other subsystems' daemon threads. Counting
    those too made the equality assertions bet on what every other thread
    happened to be doing for the two milliseconds of a window. Measured: the
    scan's own inventory here is fixed -- [32, 32, 32] on the flat shape over
    12 fresh processes -- yet runs 36378779545 / 36388525606 / 36389917865
    landed [32, 32, 36], [32, 34, 32] and [332, 632, 934]: +2/+4 on single
    measurements, moving between batches, which is noise landing inside the
    window and not a slope in the algorithm.

    Every call the scan makes is still counted, including the ones made from
    helpers it calls (``session_activity_path``, ``archived_ids``), and the
    cells assert a ``scandir`` canary so a counter that attributed nothing --
    how this instrument would fail silently, turning an equality of counts
    into an equality of zeros -- cannot pass vacuously.

    ``within`` AND ``page`` ADD TWO NARROWER TALLIES, and they exist because a
    window total is not a property of the walk. ``lstat`` is a realpath's
    syscall, and realpath inside a measured window is not only the catalogue's.
    Two producers are MEASURED here, and they are what makes a total untrustworthy
    rather than what explains any particular window: the first ``catalogue_page``
    in a process imports ``pydantic``, ``rich`` and ``sysconfig`` on the way
    through, and 42 ``lstat`` calls from import machinery landed inside one
    measured window; and ``compression.release_writer_from_finaliser`` resolves a
    session directory from ``Transcript.__del__``, on whichever thread the
    collector runs it. They are one-time or collector-timed, so window TOTALS
    between two calls compare process state as well as the walk.

    WHAT IS NOT CLAIMED: on the CI runs this cell went red for
    (``small lstat 12`` against ``6``), a stack-attributed probe of the same call
    found six lstats, all at the page's own ``resolve()``. The remaining six of
    that window are UNATTRIBUTED -- neither producer below was traced to it -- so
    the numbers a probe recorded here are evidence that in-window work need not be
    the walk's, not an account of that window's composition.

    ``counter.within`` is the calls naming a path under ``within`` (the store);
    ``counter.page`` is the subset of those the CATALOGUE asked for -- see
    :func:`_is_page_work` for why that is a corridor test rather than an identity
    test. The second is the one a cell should assert on, because it keeps the
    discrimination that matters -- a second resolution OF THE STORE BY THE PAGE
    doubles it, INCLUDING one delegated to a helper in another module -- while
    dropping work the page did not ask for. Counts stay whole for the failure
    messages that need the entire picture.
    """

    class Counter:
        def __init__(self) -> None:
            self.counts: dict[str, int] = {name: 0 for name in names}
            self.within: dict[str, int] = {name: 0 for name in names}
            self.page: dict[str, int] = {name: 0 for name in names}
            self._originals: dict[str, Callable[..., Any]] = {}
            self._thread: int = -1

        @staticmethod
        def _path_of(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if args:
                return args[0]
            return kwargs.get("path")

        def _in_scope(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
            """Does this call name a path under ``within``?"""
            if within is None:
                return False
            target = self._path_of(args, kwargs)
            if isinstance(target, int) or target is None:  # a descriptor names no path
                return False
            try:
                return Path(os.fspath(target)).is_relative_to(within)
            except (TypeError, ValueError):
                return False

        def __enter__(self) -> "Counter":
            self._thread = threading.get_ident()
            for name in names:
                real = getattr(os, name)
                self._originals[name] = real

                def wrap(real: Callable[..., Any] = real, name: str = name) -> Any:
                    def counting(*args: Any, **kwargs: Any) -> Any:
                        if threading.get_ident() == self._thread:
                            self.counts[name] += 1
                            if self._in_scope(args, kwargs):
                                self.within[name] += 1
                                if page and _is_page_work():
                                    self.page[name] += 1
                        return real(*args, **kwargs)

                    return counting

                setattr(os, name, wrap())
            return self

        def __exit__(self, *exc: Any) -> None:
            for name, real in self._originals.items():
                setattr(os, name, real)

        @property
        def total(self) -> int:
            return sum(self.counts.values())

    return Counter()


def _expire_window(root: Path) -> None:
    """Move a store's revalidation stamp past the window, as a wait would.

    The window arithmetic is the subject of several cells; actually sleeping
    ``REVALIDATE_WINDOW_S`` would make the suite slower than the code, so the
    stamp is rewritten instead — same effect on the next scan's decision, no
    wall-clock bet.
    """
    from local_operator import resume as resume_mod

    cache = resume_mod.origin_cache_path(root)
    document = json.loads(cache.read_text(encoding="utf-8"))
    document["revalidated_at"] = time.time() - resume_mod.REVALIDATE_WINDOW_S - 1
    cache.write_text(json.dumps(document), encoding="utf-8")


# ---------------------------------------------------------------------------
# The clock stays single-sourced
# ---------------------------------------------------------------------------


class TestTheRankingClockIsNotForked:
    """``session_activity`` is shared with ``session.cleanup`` on purpose: the
    picker's "most recent" and the policy's "most recent" must be the same
    directories, or the policy deletes rows the picker shows (QA round 1 Q2,
    UX round 2 U11). The fast path may change the CALL SHAPE and never the
    rule."""

    def test_the_path_form_is_the_only_body(self) -> None:
        """``session_activity`` delegates rather than duplicating the loop, so
        the two answers cannot drift apart by editing one of them."""
        import inspect

        source = inspect.getsource(session_activity)
        assert "session_activity_path" in source
        # The rule itself — iterating the activity files — lives in ONE place.
        assert "_ACTIVITY_FILES" not in source

    def test_both_forms_agree_on_every_shape(self, tmp_path: Path) -> None:
        shapes = {
            "both": _session(tmp_path, "a" * 12, transcript="{}\n", inbox="{}\n"),
            "transcript only": _session(tmp_path, "b" * 12, transcript="{}\n"),
            "inbox only": _session(tmp_path, "c" * 12, transcript=None, inbox="{}\n"),
            "neither": _session(tmp_path, "d" * 12, transcript=None),
            "absent": tmp_path / "sessions" / "nope",
        }
        for label, directory in shapes.items():
            assert session_activity(directory) == session_activity_path(
                str(directory)
            ), f"forms disagree for {label}"

    def test_the_clock_is_still_only_the_transcript_and_the_spool(self, tmp_path: Path) -> None:
        """Bookkeeping the harness writes must not restamp "last activity", and
        the DIRECTORY mtime is never the clock — that was the U11 defect."""
        directory = _session(tmp_path, "e" * 12, stamp=1000.0)
        (directory / "title-scan.json").write_text("{}", encoding="utf-8")
        os.utime(directory, (time.time(), time.time()))
        assert session_activity_path(str(directory)) == 1000.0

    def test_the_scan_and_the_policy_rank_the_same_directories(self, tmp_path: Path) -> None:
        """The property the shared clock exists to guarantee, end to end."""
        for index in range(6):
            _session(tmp_path, f"{index:012x}", stamp=1_000_000.0 + index)
        listed = [row[0] for row in _recent_sessions_with_origin(tmp_path)]
        ranked = sorted(
            (p.name for p in (tmp_path / "sessions").iterdir()),
            key=lambda name: -(retention.session_activity(tmp_path / "sessions" / name) or 0),
        )
        assert listed == ranked


# ---------------------------------------------------------------------------
# Invalidation: new activity must never be missed
# ---------------------------------------------------------------------------


class TestActivityBetweenPollsIsSeenImmediately:
    """A listing that misses new activity is a worse bug than a slow one, so
    every one of these asserts the NEXT poll — not an eventual one.

    These are the regression guard for a tempting optimisation this change
    deliberately does NOT make: gating the activity stat on the directory's
    own mtime. Appending to an existing file does not change its directory's
    mtime (POSIX only requires that for adding or removing entries; measured
    on APFS), and ``mark_session_origin`` explicitly restores the directory
    mtime after writing a marker — so a dir-mtime gate would silently miss
    both."""

    def test_an_appended_transcript_reranks_on_the_very_next_poll(self, tmp_path: Path) -> None:
        older = _session(tmp_path, "a" * 12, stamp=1000.0)
        _session(tmp_path, "b" * 12, stamp=2000.0)
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == [
            "b" * 12,
            "a" * 12,
        ]

        with (older / "transcript.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("{}\n")
        os.utime(older / "transcript.jsonl", (3000.0, 3000.0))

        rows = _recent_sessions_with_origin(tmp_path)
        assert [row[0] for row in rows] == ["a" * 12, "b" * 12]
        assert rows[0][1] == 3000.0

    def test_a_brand_new_session_appears_on_the_very_next_poll(self, tmp_path: Path) -> None:
        _session(tmp_path, "a" * 12, stamp=1000.0)
        assert len(_recent_sessions_with_origin(tmp_path)) == 1
        _session(tmp_path, "b" * 12, stamp=2000.0)
        assert len(_recent_sessions_with_origin(tmp_path)) == 2

    def test_a_first_inbox_message_makes_a_silent_directory_rank(self, tmp_path: Path) -> None:
        """Unread mail is activity waiting for a person, so a directory with
        only a spool is a row."""
        directory = _session(tmp_path, "a" * 12, transcript=None)
        assert _recent_sessions_with_origin(tmp_path) == []
        (directory / "inbox.jsonl").write_text("{}\n", encoding="utf-8")
        os.utime(directory / "inbox.jsonl", (5000.0, 5000.0))
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]

    def test_a_marker_written_after_a_listing_hides_the_session_next_poll(
        self, tmp_path: Path
    ) -> None:
        """The origin backfill stamps directories later; the gate must notice.

        ``mark_session_origin`` restores the directory's mtime after writing,
        which is exactly why the gate reads the MARKER's stat and not the
        directory's.
        """
        from local_operator.resume import mark_session_origin

        directory = _session(tmp_path, "a" * 12, stamp=1000.0)
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]
        before = directory.stat().st_mtime
        mark_session_origin(directory, "subagent")
        # The writer deliberately preserves the directory mtime, so this
        # transition is invisible to anything keyed on it.
        assert directory.stat().st_mtime == before
        assert _recent_sessions_with_origin(tmp_path) == []


# ---------------------------------------------------------------------------
# Visibility and ordering are unchanged
# ---------------------------------------------------------------------------


def _store_realpaths(run: Callable[[], Any], root: Path) -> list[str]:
    """Every ``realpath`` this call makes INTO ``root``, as the path it walked.

    ONE instrument for both spellings: ``Path.resolve()`` reaches
    ``os.path.realpath`` through pathlib's flavour at call time, and a direct
    ``os.path.realpath(...)`` reaches it too, so patching ``os.path.realpath``
    counts a resolution however the caller wrote it -- a patch on ``Path.resolve``
    alone would miss the direct spelling and vice versa.

    SCOPED TO THE STORE AND TO THE PAGE'S OWN REQUEST, and both halves are
    load-bearing. Unscoped, the count includes realpath work the page never asked
    for: import machinery resolving a module it just reached, and
    ``compression.release_writer_from_finaliser`` resolving a session directory
    from ``Transcript.__del__`` -- which names a path inside the store while the
    page runs. Path alone therefore cannot answer it, and neither can the nearest
    module: a helper the catalogue calls is the page's work even when it lives
    elsewhere. So the filter is :func:`_is_page_work` -- the catalogue in the
    synchronous corridor, with the finaliser boundary excluded -- which is what
    makes the number a fact about the page, and is what still doubles if the page
    or a helper it delegates to resolves the store twice.

    Counts CALLS, not syscalls, and that is what makes it portable:
    ``lstat`` is a realpath's syscall whose count is the DEPTH of the path it
    walks, so one extra resolution of one store reads as ``+6`` on a CI temp path
    and ``+10`` under macOS's ``/private`` detour, and two shapes sitting on paths
    of different depth cannot be compared by that number at all.

    Thread-scoped for the reason :func:`_counting` is: the suite runs threads
    beside this measurement, and a resolve one of them made would otherwise be
    read as the page's own work.
    """
    calls: list[str] = []
    real = os.path.realpath
    thread = threading.get_ident()

    def counting(path: Any, *args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == thread and _is_page_work():
            try:
                if Path(os.fspath(path)).is_relative_to(root):
                    calls.append(os.fspath(path))
            except (TypeError, ValueError):
                pass
        return real(path, *args, **kwargs)

    os.path.realpath = counting  # type: ignore[assignment]
    try:
        run()
    finally:
        os.path.realpath = real  # type: ignore[assignment]
    return calls


def _band(store: Path, *, visible: int, hidden: int) -> None:
    """A store with two populations, every visible session carrying a binding.

    The hidden population is what makes the scan's own skip observable at all: it
    is ~91% of a real store and costs zero syscalls when the skip is armed, so a
    fixture without it cannot tell "the scan did not grow" from "there was
    nothing there to walk".
    """
    from local_operator.resume import write_session_attachment

    for index in range(hidden):
        _session(store, f"sub{index:08d}", transcript="{}\n", origin="subagent", stamp=1_000.0)
    for index in range(visible):
        session_id = f"chat{index:07d}"
        _session(
            store,
            session_id,
            transcript="{}\n",
            stamp=1_000.0 + index,
            created=1_000.0 + index,
        )
        # Through the real writer: the census reads what a session stores.
        write_session_attachment(store / "sessions" / session_id, team="lopdev", agent="", goal="")


class TestAScopedPageIsTheSameScan:
    """T4, as a structural invariant rather than as a wall-clock bound.

    The claim the page buys: a scope is a FILTER over the ranking the scan already
    built, so neither the scope nor the page size adds a walk. Measured on a
    40-visible / 200-hidden store, warm: ``scandir`` is 3 for every shape, and the
    ``stat`` difference between a scoped page and an unscoped page of the SAME
    limit is exactly the visible population -- one ``attachment.json`` stat per
    candidate, which is the census (see ``TestAScopedPageReadsTheCensusOnce`` in
    ``test_catalog_scope.py`` for the read half).

    WHAT IT DELIBERATELY DOES NOT CLAIM: ``load_catalog``'s TOTAL syscall count
    does grow with ``limit``, because hydration is per-page-row and that is the one
    thing a page size is supposed to buy. The scan is the term that must not move,
    and the existing cost model above pins the same property for the unstructured
    call.

    AND WHAT A WINDOW TOTAL CANNOT MEASURE. ``lstat`` is a realpath's syscall, and
    realpath happens in a window without the page asking for it: import machinery
    resolving a module the first time a code path reaches it, and a writer-lock
    finaliser releasing a session directory from a collector that can run on this
    thread mid-call. A shard therefore reported ``lstat 12`` against ``6`` for
    byte-identical code -- and a stack-attributed probe of the SAME call on the
    SAME worker found six, all at ``catalog.py:1702``, which leaves the other six
    UNATTRIBUTED. So the cells below assert the page's own share of those counts
    (see :func:`_counting`), which is the term a page size or a scope must not
    move -- including work the page delegates to a helper -- and
    ``test_the_store_root_is_resolved_once_per_page`` pins the absolute number.
    """

    @staticmethod
    def _profile(run: Callable[[], Any]) -> dict[str, int]:
        with _counting() as counter:
            run()
        return dict(counter.counts)

    @staticmethod
    def _profile_scoped(
        run: Callable[[], Any], root: Path
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        """One call's profile: the whole window, the store's share, and the page's.

        Three numbers from one pass, deliberately: re-running a shape to measure
        it twice would measure a different memo state, and the point of the set
        is that the TOTAL may carry work that is not the walk's while the last,
        narrowest one may not -- it is the page's own store resolutions.
        """
        with _counting(within=root, page=True) as counter:
            run()
        return dict(counter.counts), dict(counter.within), dict(counter.page)

    def test_the_walk_is_identical_at_every_page_size_and_scope(self, tmp_path: Path) -> None:
        _band(tmp_path, visible=40, hidden=200)
        # Warm the birth memo first: this is about the WALK, not about which memo
        # a first call happens to fill.
        catalogue_page(tmp_path, limit=5)

        small, small_store, small_page = self._profile_scoped(
            lambda: catalogue_page(tmp_path, limit=5), tmp_path
        )
        large, large_store, large_page = self._profile_scoped(
            lambda: catalogue_page(tmp_path, limit=200), tmp_path
        )
        scoped, scoped_store, scoped_page = self._profile_scoped(
            lambda: catalogue_page(tmp_path, scope=CatalogueScope("team", "lopdev"), limit=25),
            tmp_path,
        )

        assert small["scandir"] == large["scandir"] == scoped["scandir"], (
            small,
            large,
            scoped,
        )
        # The hidden population still costs nothing: the skip is armed by the
        # inode the scandir batch already carried, and 200 hidden directories add
        # no per-directory stat to any shape.
        #
        # THE LSTAT CLAIM IS SCOPED TO THE PAGE'S OWN STORE RESOLUTIONS, and that
        # is the fix for a cell that went red in CI and nowhere else: `small`
        # counted 12 lstats against 6 on a Linux shard (and `scoped` 18 against 6
        # a month earlier) for byte-identical code that passes here, in the
        # failing shard's own replay order. `lstat` is a realpath's syscall, and
        # realpath inside a measured window is not only the catalogue's -- the
        # first page in a process imports pydantic, rich and sysconfig through
        # it, and a writer lock finaliser resolves a SESSION DIRECTORY, inside the
        # store, on whatever thread collects it. So neither a raw total nor a
        # path prefix identifies the walk; the page's own resolution does, and
        # THAT must not move with the page size or the scope. What still fails
        # here is a second resolution of the store BY the page, which is the
        # defect worth catching -- see `test_..._resolved_once_per_page` below.
        lapsed_ms = lapsed_visible_ms()
        assert small_page["lstat"] > 0, (
            "canary: the store-scoped tally attributed nothing to the page, so the "
            f"equality below would pass vacuously: small={small_page} root={tmp_path}"
        )
        assert scoped_page["lstat"] == small_page["lstat"] == large_page["lstat"], (
            f"walk moved: small={small} large={large} scoped={scoped} "
            f"page_lstat small={small_page} large={large_page} scoped={scoped_page} "
            f"store_lstat small={small_store} large={large_store} scoped={scoped_store} "
            f"lapsed_ms={lapsed_ms} now={time.time():.3f} root={tmp_path}"
        )

    def test_a_scoped_page_adds_exactly_one_stat_per_visible_session(self, tmp_path: Path) -> None:
        """The census is bounded by the STORE, not by the page.

        Both calls ask for the same 5 rows, so the only difference is the binding
        read -- and it is exactly one ``stat`` per visible session, whatever the
        page size, because the filter and the counts share it.
        """
        _band(tmp_path, visible=40, hidden=200)
        catalogue_page(tmp_path, limit=5)

        plain = self._profile(lambda: catalogue_page(tmp_path, limit=5))
        scoped = self._profile(
            lambda: catalogue_page(tmp_path, scope=CatalogueScope("team", "lopdev"), limit=5)
        )
        counted = self._profile(lambda: catalogue_page(tmp_path, limit=5, with_counts=True))

        assert scoped["stat"] - plain["stat"] == 40, (plain, scoped)
        # And a scoped page costs what the HEAD answer the client actually sends
        # costs, because the census is the same read -- there is no third term.
        assert counted["stat"] == scoped["stat"], (scoped, counted)

    def test_the_store_root_is_resolved_once_per_page(self, tmp_path: Path) -> None:
        """One realpath of the store per page -- whatever the page size, or the scope.

        WHAT THIS PINS: resolving the store is the page's own bookkeeping, so the
        number of resolutions may not depend on how many rows the caller asked
        for. A page that resolves the same root twice pays a duplicate realpath --
        one ``lstat`` per path component -- on every scan, which is the poll the
        sidebar re-runs every two seconds.

        WHY A CALL COUNT RATHER THAN THE ``_counting`` PROFILE ABOVE: that cell
        compares ``lstat`` counts, which are path DEPTH on the machine that runs
        them, so the same doubling reads +6 in CI and +10 on macOS and the test
        cannot be reproduced where it is written. How many times the page resolves
        the root it was handed is the same number everywhere.

        WHAT IT IS NOT: a claim about every realpath in the window. Realpath is
        not only the catalogue's (see :func:`_store_realpaths`), so the count is
        scoped to the store and an unrelated resolution cannot fail it.
        """
        _band(tmp_path, visible=40, hidden=200)
        # Warm the birth memo first, exactly as the walk cell above does: this is
        # about the RESOLUTION the page performs, not about which memo a first
        # call happens to fill.
        catalogue_page(tmp_path, limit=5)

        store_root = str(tmp_path / "sessions")
        small = _store_realpaths(lambda: catalogue_page(tmp_path, limit=5), tmp_path)
        large = _store_realpaths(lambda: catalogue_page(tmp_path, limit=200), tmp_path)
        scoped = _store_realpaths(
            lambda: catalogue_page(tmp_path, scope=CatalogueScope("team", "lopdev"), limit=25),
            tmp_path,
        )

        assert small == large == scoped == [store_root], (
            f"the page resolved the store {len(small)}/{len(large)}/{len(scoped)} "
            f"times (limit=5 / limit=200 / scoped), expected exactly "
            f"{[store_root]}: small={small} large={large} scoped={scoped}"
        )

    def test_the_instrument_ignores_the_same_path_resolved_elsewhere(self, tmp_path: Path) -> None:
        """Two-way control for the instrument the cells above are built on.

        THE NEGATIVE HALF is what keeps them honest. A resolution of the store
        root issued from THIS module names a path inside the store, so a path
        prefix alone would credit it to the page -- and that is precisely the case
        that must not count. THE POSITIVE HALF runs the page through the SAME
        instrument and requires the resolution to be counted, so a helper that
        attributed nothing cannot pass this cell by returning empty both times.
        """
        _band(tmp_path, visible=40, hidden=200)
        catalogue_page(tmp_path, limit=5)
        store_root = tmp_path / "sessions"

        assert _store_realpaths(store_root.resolve, tmp_path) == []
        assert _store_realpaths(lambda: catalogue_page(tmp_path, limit=5), tmp_path) == [
            str(store_root)
        ]

    def test_helper_delegated_resolve_is_counted_as_page_work(self, tmp_path: Path) -> None:
        """A second resolution hidden in a HELPER is still the page's work.

        REVIEW R1 and QA Q1 found the same hole, independently: filtering on the
        identity of the *nearest* product frame made ``catalogue_page -> helper ->
        resolve`` look exactly like unrelated work, so a gratuitous extra realpath
        made from a helper inside the page passed every assertion (`within` 4
        against 2, the page tally unmoved). The instrument now scopes by the SYNC
        CORRIDOR -- catalogue code anywhere between the call and the page -- so a
        helper's resolution doubles the count and fails the cells above.

        The helper here lives in this module and is called from ``_hydrate`` on the
        page's own stack, which is what a helper in another module is too: same
        corridor, same accounting.
        """
        _band(tmp_path, visible=40, hidden=200)
        catalogue_page(tmp_path, limit=5)
        store_root = str(tmp_path / "sessions")

        real_hydrate = session_catalog._hydrate
        delegated: list[Path] = []

        def resolve_as_a_helper(directory: Path, source: Any, entries: Any) -> Any:
            delegated.append((directory / "sessions").resolve())
            return real_hydrate(directory, source, entries)

        session_catalog._hydrate = resolve_as_a_helper  # type: ignore[assignment]
        try:
            seen = _store_realpaths(lambda: catalogue_page(tmp_path, limit=5), tmp_path)
        finally:
            session_catalog._hydrate = real_hydrate

        assert delegated == [tmp_path / "sessions"], "fixture: the helper never resolved"
        assert seen == [store_root, store_root], seen

    def test_the_instrument_ignores_a_finaliser_resolving_the_store_inside_the_call(
        self, tmp_path: Path
    ) -> None:
        """The collector's work is not the page's, even mid-call and inside the store.

        ``compression.release_writer_from_finaliser`` resolves a session directory
        from ``Transcript.__del__``, on whichever thread the collector runs it on.
        That resolution names a path INSIDE the store while the page is further out
        on the same stack, so neither a path prefix nor "the catalogue is somewhere
        in the stack" can exclude it. The boundary is therefore explicit: a
        ``__del__`` nearer than catalogue code means the collector initiated it --
        including when catalogue code itself dropped the object, because the work
        still belongs to the finaliser.
        """
        _band(tmp_path, visible=40, hidden=200)
        catalogue_page(tmp_path, limit=5)
        store_root = str(tmp_path / "sessions")

        real_hydrate = session_catalog._hydrate
        finalised: list[Path] = []

        class Finaliser:
            def __del__(self) -> None:
                finalised.append((tmp_path / "sessions").resolve())

        def hydrating_with_a_finaliser(directory: Path, source: Any, entries: Any) -> Any:
            dropped = Finaliser()
            del dropped  # __del__ runs here, inside the page's own call
            gc.collect()
            return real_hydrate(directory, source, entries)

        session_catalog._hydrate = hydrating_with_a_finaliser  # type: ignore[assignment]
        try:
            seen = _store_realpaths(lambda: catalogue_page(tmp_path, limit=5), tmp_path)
        finally:
            session_catalog._hydrate = real_hydrate

        assert finalised == [tmp_path / "sessions"], "fixture: the finaliser never resolved"
        assert seen == [store_root], seen

    def test_the_instrument_ignores_a_non_store_path_resolved_inside_the_call(
        self, tmp_path: Path
    ) -> None:
        """Import machinery's resolution inside a window is not the page's work.

        The first ``catalogue_page`` in a process imports modules on the way
        through, and import machinery realpaths the paths it resolves. Those name
        paths OUTSIDE the store, so the store scope drops them; this pins it, with
        the page's own store resolution still counted in the same window.
        """
        _band(tmp_path, visible=40, hidden=200)
        catalogue_page(tmp_path, limit=5)
        store_root = str(tmp_path / "sessions")

        real_hydrate = session_catalog._hydrate
        outside: list[Path] = []

        def resolving_a_module_path(directory: Path, source: Any, entries: Any) -> Any:
            outside.append(Path(session_catalog.__file__).resolve())
            return real_hydrate(directory, source, entries)

        session_catalog._hydrate = resolving_a_module_path  # type: ignore[assignment]
        try:
            seen = _store_realpaths(lambda: catalogue_page(tmp_path, limit=5), tmp_path)
        finally:
            session_catalog._hydrate = real_hydrate

        assert outside and outside[0].is_absolute(), "fixture: no outside path resolved"
        assert seen == [store_root], seen

    def test_a_warm_census_re_reads_no_binding(self, tmp_path: Path) -> None:
        """T5's stat half: an unchanged store is answered from the memo.

        The stats stay (the memo is validated by each sidecar's
        inode/mtime/size), and the READS the memo saves are asserted in
        ``test_catalog_scope.py``; what this pins is that the second call is not
        slower than the first by any walk it started.
        """
        _band(tmp_path, visible=40, hidden=200)

        # Everything BUT the binding memo is warmed first: a store's first call
        # pays for the row cache as well, and this test is about one memo.
        catalogue_page(tmp_path, limit=25)
        session_catalog._BINDING_MEMO.clear()
        cold = self._profile(lambda: catalogue_page(tmp_path, limit=25, with_counts=True))
        warm = self._profile(lambda: catalogue_page(tmp_path, limit=25, with_counts=True))

        assert warm == cold, (cold, warm)


class TestTheListingIsUnchanged:
    """Reordering the gates is only sound because they are a CONJUNCTION: a row
    needs activity AND user-visibility, so asking the selective question first
    cannot change the answer."""

    def test_every_awkward_shape_lands_on_the_right_side(self, tmp_path: Path) -> None:
        _session(tmp_path, "a" * 12, stamp=5000.0)  # plain user session
        _session(tmp_path, "b" * 12, origin="fork", stamp=4000.0)  # visible
        _session(tmp_path, "c" * 12, origin="subagent", stamp=9000.0)  # hidden
        _session(tmp_path, "d" * 12, transcript=None)  # no activity
        _session(tmp_path, "e" * 12, transcript=None, inbox="{}\n", stamp=3000.0)
        # A corrupt marker reads as the user's own session rather than
        # vanishing: existence gates the READ, never the verdict.
        corrupt = _session(tmp_path, "f" * 12, stamp=2000.0)
        (corrupt / "origin.json").write_text("{not json", encoding="utf-8")

        rows = _recent_sessions_with_origin(tmp_path)
        assert [row[0] for row in rows] == ["a" * 12, "b" * 12, "e" * 12, "f" * 12]
        assert dict((row[0], row[2]) for row in rows)["b" * 12] == "fork"

    def test_equal_stamps_break_on_the_id_ascending(self, tmp_path: Path) -> None:
        """A stable tie order is load-bearing: with an unstable one the policy's
        first page and the picker's disagreed (QA round 2, Q10)."""
        for name in ("c", "a", "b"):
            _session(tmp_path, name * 12, stamp=7000.0)
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == [
            "a" * 12,
            "b" * 12,
            "c" * 12,
        ]

    def test_the_verdict_cache_still_answers_identically(self, tmp_path: Path) -> None:
        """Two consecutive scans agree; the second is served from the cache."""
        _session(tmp_path, "a" * 12, stamp=5000.0)
        _session(tmp_path, "b" * 12, origin="subagent", stamp=6000.0)
        _session(tmp_path, "c" * 12, origin="fork", stamp=7000.0)
        assert _recent_sessions_with_origin(tmp_path) == _recent_sessions_with_origin(tmp_path)


# ---------------------------------------------------------------------------
# The cost model
# ---------------------------------------------------------------------------


class TestThePollsPerDirectoryCostIsBounded:
    """These pin the PER-DIRECTORY cost, which is now O(the user's own
    sessions) rather than O(the store).

    A directory already known to be hidden is skipped before its marker is
    stat'd, for zero syscalls. What remains O(total entries) is the single
    batched ``scandir`` — one call, not a stat each — so these tests assert a
    FLAT syscall count as the hidden population grows, which is precisely the
    assertion the previous round lacked and which would have caught #867's
    original overstatement.

    Asserted as syscall counts, not wall-clock: timings on a loaded machine
    measure contention, syscall counts measure the algorithm."""

    def test_a_hidden_session_costs_no_syscalls_at_all(self, tmp_path: Path) -> None:
        """The steady-state poll skips a known-hidden directory whole.

        One ``scandir`` for the store and nothing else: ``DirEntry.inode()``
        and ``is_dir()`` are both answered from the ``readdir`` batch that call
        already paid for.
        """
        for index in range(50):
            _session(tmp_path, f"{index:012x}", origin="subagent", stamp=1000.0)
        # Two warm-ups: the first builds the verdict cache AND is the cold-start
        # revalidating scan, so the second is the first poll able to use it.
        _recent_sessions_with_origin(tmp_path)
        _recent_sessions_with_origin(tmp_path)

        # Warm poll pays 1 ``scandir`` + 1 constant ``os.stat(origin-verdicts.json)``
        # (via ``_ORIGIN_CACHE``, eliminating multi-MB JSON open/read/parse) and
        # 0 per-session stats.
        import builtins
        import io

        cache_opens = 0
        real_open = io.open

        def counting_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal cache_opens
            if str(file).endswith("origin-verdicts.json"):
                cache_opens += 1
            return real_open(file, *args, **kwargs)

        orig_open = builtins.open, io.open
        builtins.open = io.open = counting_open  # type: ignore[assignment]
        try:
            with _counting() as counter:
                _recent_sessions_with_origin(tmp_path)
        finally:
            builtins.open, io.open = orig_open  # type: ignore[assignment]
        assert counter.counts["scandir"] == 1
        assert counter.counts["stat"] == 1
        assert counter.total == 2
        assert cache_opens == 0, "warm origin_cache hit must not open/re-parse the file"

    def test_the_scan_does_not_open_every_session_directory(self, tmp_path: Path) -> None:
        """``load_catalog`` located ``desktop.json`` with ``glob("*/desktop.json")``,
        whose directory-component wildcard enumerates every session directory —
        1,946 ``scandir`` calls per poll on the reporting machine to find one
        file. A stat answers the same question."""
        for index in range(40):
            _session(tmp_path, f"{index:012x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "f" * 12, stamp=2000.0)
        load_catalog(tmp_path)  # warm every cache

        with _counting() as counter:
            load_catalog(tmp_path)
        # A small constant: the sessions directory itself, plus whatever the
        # registry and attention stores read. Emphatically not one per session.
        assert counter.counts["scandir"] < 10

    def test_the_cost_is_flat_as_the_hidden_population_grows(self, tmp_path: Path) -> None:
        """THE DECISIVE ASSERTION: users held fixed, hidden directories varied.

        This is the shape of the experiment, run in miniature. A cost that
        tracks the STORE rises with each batch; a cost that tracks the USER's
        sessions does not move at all. The previous implementation adds one stat
        per directory here and fails on the first batch, which is exactly the
        guard the earlier round lacked — a ladder that grows both populations
        together cannot tell the two hypotheses apart, and that is how #867
        shipped a claim bigger than its measurement.

        Asserted as EQUALITY, not a bound: 'flat' is the property, and a
        tolerance would let the slope creep back in unnoticed.
        """
        for index in range(10):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)

        measurements = []
        for batch in range(3):
            for index in range(200):
                _session(
                    tmp_path,
                    f"sub{batch:03x}{index:06x}",
                    origin="subagent",
                    stamp=500.0,
                )
            # Two scans: the first discovers the new directories, the second is
            # the steady state the sidebar actually pays.
            _recent_sessions_with_origin(tmp_path)
            _recent_sessions_with_origin(tmp_path)
            with _counting() as counter:
                rows = _recent_sessions_with_origin(tmp_path)
            # Canary for the INSTRUMENT, not another bound on the scan: a
            # counter that attributed nothing would satisfy the equality above
            # with zeros. The scan always reads the store directory once per
            # poll, so this must be seen on every measurement.
            assert counter.counts["scandir"] == 1, counter.counts
            measurements.append(counter.total)
            assert len(rows) == 10, "the listing must not move while cost is measured"

        assert measurements[0] == measurements[1] == measurements[2], measurements

    def test_the_cost_is_linear_in_directories_that_are_neither_listed_nor_hidden(
        self, tmp_path: Path
    ) -> None:
        """WHERE THE FLATNESS ABOVE STOPS — recorded, not left to be discovered.

        A directory with neither an origin marker nor any activity is in
        neither ``rows`` nor ``hidden_names``. It therefore can never arm the
        zero-syscall skip, and pays its origin stat on every poll forever while
        never being listable. The test above grows the store with HIDDEN
        directories, which is exactly the population the skip handles, so it
        reports flat while this cost rises — the same blind spot that let #867
        present a true statement about one axis as a general scaling property
        (agent review round 1, R1).

        This is deliberately a POSITIVE assertion of the limit rather than a
        bound to be improved: the honest claim is O(user sessions + directories
        that are neither listed nor cached-hidden), and a test that merely
        capped the cost would let the qualifier quietly detach from the number.
        Fixing the cost is refused on purpose — caching "unmarked" would serve a
        stale verdict for a directory the backfill stamps later — so this pins
        the consequence of that refusal.

        Asserted as a strict rise per batch rather than an exact slope: the
        per-directory constant is an implementation detail (~4 syscalls today,
        origin stat plus desktop probe), while "not flat" is the property.
        """
        for index in range(10):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(50):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0)

        measurements = []
        for batch in range(3):
            for index in range(100):
                # No transcript and no origin marker: the shape an idle
                # open-and-quit launch leaves behind.
                (tmp_path / "sessions" / f"idle{batch:03x}{index:06x}").mkdir(parents=True)
            _recent_sessions_with_origin(tmp_path)
            _recent_sessions_with_origin(tmp_path)
            with _counting() as counter:
                rows = _recent_sessions_with_origin(tmp_path)
            assert counter.counts["scandir"] == 1, counter.counts
            measurements.append(counter.total)
            assert len(rows) == 10, "a never-active directory is never listable"

        assert measurements[0] < measurements[1] < measurements[2], measurements
        first_step = measurements[1] - measurements[0]
        second_step = measurements[2] - measurements[1]
        assert first_step == second_step, (measurements, "linear, not accelerating")
        assert first_step >= 100, "at least one syscall per never-active directory"

    def test_the_desktop_probe_skips_known_hidden_directories(self, tmp_path: Path) -> None:
        """``load_catalog``'s SECOND O(store) stat, removed the same way.

        It probed ``desktop.json`` in every directory the listing did not
        return, which is the ~91% hidden population. A hidden directory cannot
        carry a desktop marker — ``DesktopSessions.create`` is the only writer
        and mints a fresh directory it never marks — so the probe asked a
        question already answered. This is half the total saving, so it gets its
        own pin.
        """
        for index in range(60):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "f" * 12, stamp=2000.0)
        load_catalog(tmp_path)
        load_catalog(tmp_path)

        with _counting() as counter:
            load_catalog(tmp_path)
        # Well under one per hidden directory. Left as a bound rather than an
        # equality because ``load_catalog`` also reads the registry and the
        # attention store, whose constant is not this test's subject.
        assert counter.counts["stat"] < 60

    def test_a_directory_carrying_both_markers_resolves_to_the_origin_verdict(
        self, tmp_path: Path
    ) -> None:
        """PINS THE CROSS-MODULE INVARIANT THE PROBE SKIP RESTS ON.

        The skip above is sound because ``desktop.json`` has exactly one writer
        (``DesktopSessions.create``), which mints a fresh directory and never
        writes an origin marker into it — so a directory cannot carry both.
        That is correct today, but it is a coupling between two modules
        enforced only by prose: a future writer in ``desktop_sessions.py`` that
        stamped a desktop marker into an existing session directory would
        silently drop that row, with nothing failing (agent review round 1, R4).

        This asserts what the code does today so that change trips HERE, next to
        the reasoning, rather than as a missing sidebar row somebody bisects
        later. The behaviour pinned is deliberately the current one, not a
        wished-for one: the origin verdict WINS, the both-marker directory is
        hidden and its draft is not offered, and a legitimate desktop draft
        beside it is unaffected. If the single-writer premise is ever
        intentionally broken, this test is the place to state the new rule.
        """
        both = tmp_path / "sessions" / ("b" * 12)
        both.mkdir(parents=True)
        (both / "origin.json").write_text(json.dumps({"origin": "subagent"}), encoding="utf-8")
        (both / "desktop.json").write_text(json.dumps({"title": "draft"}), encoding="utf-8")
        # The shape the probe legitimately exists to find, as a control: if the
        # skip ever swallowed drafts wholesale this row would vanish too.
        draft = tmp_path / "sessions" / ("c" * 12)
        draft.mkdir(parents=True)
        (draft / "desktop.json").write_text(json.dumps({"title": "real"}), encoding="utf-8")

        # Across an armed poll as well as the cold one: the skip is what makes
        # the second cheap, so the verdict must not differ between them.
        for poll in range(3):
            rows = _recent_sessions_with_origin(tmp_path)
            catalog = [entry.id for entry in load_catalog(tmp_path)]
            assert [row[0] for row in rows] == [], f"poll {poll}: origin marker hides the row"
            assert catalog == ["c" * 12], f"poll {poll}: the legitimate draft is still offered"


# ---------------------------------------------------------------------------
# The hidden-skip fast path: what makes skipping a directory safe
# ---------------------------------------------------------------------------


class TestTheHiddenSkipCannotHideRealWork:
    """The fast path returns an answer WITHOUT looking at the directory, so
    every way that answer could be wrong is a real session missing from the
    picker — the severe failure this design exists to avoid.

    Each test here corresponds to one of the repairs the design carries: the
    inode qualification (id reuse), the revalidation epoch and the cold start
    (a hand-deleted marker), and the fail-safe that a corrupt marker is never
    memoised as hidden in the first place."""

    def test_a_recreated_id_is_visible_rather_than_serving_a_dead_verdict(
        self, tmp_path: Path
    ) -> None:
        """ID REUSE — the case that motivates the inode qualification.

        Delete a subagent directory, then create a REAL session under the same
        12-hex id. Keyed on the name alone the dead directory's hidden verdict
        is served for the live session, and the ONLY thing that ever repairs it
        is the epoch.

        The inode is what usually repairs it sooner, and how much sooner is a
        property of the FILESYSTEM, which is why this test asserts two
        different bars:

        * where the inode is REALLOCATED on recreate (measured on APFS:
          912841799 -> 912841800), the recreated id misses the cache and is
          visible on the VERY NEXT poll;
        * where it is RECYCLED immediately (measured on ext4 in
          ``python:3.12-slim``: 67634 -> 67634), the skip still fires and the
          session is hidden until the epoch — the documented degradation, since
          the inode is a hint and never a source of truth.

        Both are asserted rather than one being assumed, because the CI matrix
        runs both filesystems and an assertion written for APFS alone is how a
        Linux-only failure ships. What is NOT allowed on either is the session
        staying invisible forever, so the revalidation bar is checked
        unconditionally at the end.
        """
        import shutil

        reused = "a" * 12
        directory = _session(tmp_path, reused, origin="subagent", stamp=1000.0)
        before_ino = directory.stat().st_ino
        _session(tmp_path, "b" * 12, stamp=2000.0)
        _recent_sessions_with_origin(tmp_path)
        # Arm the fast path: this is the poll that would serve the stale answer.
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["b" * 12]

        shutil.rmtree(tmp_path / "sessions" / reused)
        recreated = _session(tmp_path, reused, stamp=3000.0)
        reallocated = recreated.stat().st_ino != before_ino

        listed = [row[0] for row in _recent_sessions_with_origin(tmp_path)]
        if reallocated:
            assert listed == [reused, "b" * 12], "a moved inode must miss the cache at once"
        else:
            assert listed == ["b" * 12], "a recycled inode degrades to the epoch, by design"

        # The bar that holds on EVERY filesystem: never invisible for good.
        from local_operator import resume as resume_mod

        resume_mod._SCAN_COUNT[str(tmp_path)] = resume_mod.REVALIDATE_EVERY
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == [reused, "b" * 12]

    def test_a_missing_inode_degrades_to_the_slow_path_not_to_a_guess(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Inode behaviour was measured on APFS; a filesystem that cannot
        supply one must stay CORRECT, merely slower.

        Simulated by making ``DirEntry.inode()`` raise, which is the shape of
        the failure on a filesystem that does not answer it. The listing must
        be unchanged and the marker must be re-read — never a cached verdict
        accepted on a key that could not be qualified.
        """
        _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        _session(tmp_path, "b" * 12, stamp=2000.0)
        with_inode = _recent_sessions_with_origin(tmp_path)
        _recent_sessions_with_origin(tmp_path)

        real_scandir = os.scandir

        class _NoInode:
            """A DirEntry whose inode is unavailable, delegating everything else."""

            def __init__(self, entry: Any) -> None:
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def inode(self) -> int:
                raise OSError("inode unavailable on this filesystem")

            def __getattr__(self, item: str) -> Any:
                return getattr(self._entry, item)

        class _Scan:
            """Both a context manager and an iterator, exactly as
            ``os.scandir`` returns — the scan uses it as both."""

            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __iter__(self) -> Any:
                return (_NoInode(entry) for entry in self._inner)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *exc: Any) -> None:
                self._inner.close()

        monkeypatch.setattr(os, "scandir", lambda path: _Scan(real_scandir(path)))
        assert _recent_sessions_with_origin(tmp_path) == with_inode

    def test_a_hand_deleted_marker_is_repaired_by_revalidation(self, tmp_path: Path) -> None:
        """Deleting ``origin.json`` is a SUPPORTED un-hide gesture.

        The origin backfill refuses to re-stamp an existing marker precisely so
        that a marker a human removed is not silently written back, so a
        permanent skip would answer that gesture with a session hidden forever.
        The epoch bounds it: while the fast path is armed the session stays
        hidden, and the revalidating poll finds it.
        """
        from local_operator import resume as resume_mod

        directory = _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        _recent_sessions_with_origin(tmp_path)
        assert _recent_sessions_with_origin(tmp_path) == []

        (directory / "origin.json").unlink()
        assert _recent_sessions_with_origin(tmp_path) == [], "stale while armed, by design"

        # Drive the counter to the epoch rather than waiting 150 polls: the
        # arithmetic is the subject, not the wall time.
        resume_mod._SCAN_COUNT[str(tmp_path)] = resume_mod.REVALIDATE_EVERY
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]

    def test_a_cold_start_repairs_a_stale_verdict_once_the_window_expires(
        self, tmp_path: Path
    ) -> None:
        """A fresh process revalidates when the store's stamp is older than
        ``REVALIDATE_WINDOW_S`` — the repair the epoch was the only owner of,
        now shared with a bound counted in WALL-CLOCK rather than in one
        process's polls, so it also covers a store whose only callers are
        one-shot CLIs (which never reach the epoch at all).

        ``REVALIDATE_WINDOW_S`` is set stale by rewriting the stamp rather than
        waiting it out; see :func:`_expire_window`.
        """
        from local_operator import resume as resume_mod

        directory = _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        _recent_sessions_with_origin(tmp_path)
        _recent_sessions_with_origin(tmp_path)
        (directory / "origin.json").unlink()
        assert _recent_sessions_with_origin(tmp_path) == []

        _expire_window(tmp_path)
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)  # a fresh process
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]

    def test_a_cold_start_arms_while_the_revalidation_window_is_fresh(self, tmp_path: Path) -> None:
        """THE DELIBERATE BEHAVIOUR CHANGE, pinned so nobody "fixes" it back
        silently: a fresh process INSIDE the window serves the armed fast path
        rather than repairing a just-deleted marker on the spot.

        That is what makes a one-shot caller cheap — ``lop sessions`` pays the
        armed scan, not the revalidating one, whenever some process revalidated
        within the window — and the price is stated where the window is: the
        hand-edit is noticed when the window expires instead of when the
        process starts. The companion test above is the other half; together
        they pin the bound the old "cold start always revalidates" rule is
        replaced by (per wall-clock, where it used to be per process).
        """
        from local_operator import resume as resume_mod

        directory = _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        _recent_sessions_with_origin(tmp_path)  # cold start: revalidates AND stamps
        (directory / "origin.json").unlink()

        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)  # a fresh process
        assert _recent_sessions_with_origin(tmp_path) == [], "fresh stamp: armed, by design"

    def test_a_corrupt_marker_stays_visible_on_every_poll(self, tmp_path: Path) -> None:
        """The fail-safe the fast path must not invert.

        A truncated or hand-edited marker parses to ``""`` — the user's own
        session — so it is never a HIDDEN verdict and can never arm the skip.
        Asserted over five consecutive polls because the bug this guards
        against is one that appears only once the cache is warm.
        """
        corrupt = _session(tmp_path, "a" * 12, stamp=1000.0)
        (corrupt / "origin.json").write_text('{"origin": "suba', encoding="utf-8")
        # Cut inside a multi-byte character: the read must not raise either.
        truncated = _session(tmp_path, "b" * 12, stamp=900.0)
        (truncated / "origin.json").write_bytes('{"origin": "sübagent'.encode("utf-8")[:-3])

        for poll in range(5):
            listed = [row[0] for row in _recent_sessions_with_origin(tmp_path)]
            assert listed == ["a" * 12, "b" * 12], f"vanished on poll {poll}"

    def test_an_unreadable_marker_is_never_memoised_as_a_verdict(self, tmp_path: Path) -> None:
        """A transient EMFILE describes the MOMENT, not the file.

        The scan creates descriptor pressure itself, so a read failure must
        fall through and be retried on the next scan rather than being frozen
        into the cache for the life of the marker. The session stays visible
        (fail-safe) and the verdict is re-derived once the read succeeds.
        """
        from local_operator import resume as resume_mod

        directory = _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        real_read = resume_mod._session_origin_read
        calls: list[Path] = []

        def failing(path: Path) -> tuple[str, bool]:
            calls.append(path)
            return "", False

        resume_mod._session_origin_read = failing  # type: ignore[assignment]
        try:
            assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]
            assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]
            assert len(calls) == 2, "an unreadable marker must be re-read, not memoised"
        finally:
            resume_mod._session_origin_read = real_read  # type: ignore[assignment]

        assert directory.is_dir()
        # Once the read succeeds the verdict is derived normally and the
        # session hides, proving nothing wrong was cached in the meantime.
        assert _recent_sessions_with_origin(tmp_path) == []

    def test_a_new_subagent_hides_immediately_while_the_fast_path_is_armed(
        self, tmp_path: Path
    ) -> None:
        """The skip only ever SUPPRESSES work for a directory already known
        hidden; an unknown directory always takes the slow path, so a subagent
        created mid-poll-cycle is hidden on the very next poll rather than
        waiting for an epoch."""
        _session(tmp_path, "a" * 12, stamp=1000.0)
        _recent_sessions_with_origin(tmp_path)
        _recent_sessions_with_origin(tmp_path)

        _session(tmp_path, "b" * 12, origin="subagent", stamp=2000.0)
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]

    def test_the_skip_does_not_change_the_listing_on_any_awkward_shape(
        self, tmp_path: Path
    ) -> None:
        """Every shape at once, over enough polls that the fast path is armed
        for all of them. The listing is the contract; the cost is not allowed
        to buy a different one."""
        _session(tmp_path, "a" * 12, stamp=5000.0)
        _session(tmp_path, "b" * 12, origin="fork", stamp=4000.0)
        _session(tmp_path, "c" * 12, origin="subagent", stamp=9000.0)
        _session(tmp_path, "d" * 12, transcript=None)
        _session(tmp_path, "e" * 12, transcript=None, inbox="{}\n", stamp=3000.0)
        _session(tmp_path, "f" * 12, origin="subagent", transcript=None)

        expected = ["a" * 12, "b" * 12, "e" * 12]
        for poll in range(4):
            assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == expected, poll

    def test_a_symlinked_session_directory_agrees_across_polls(self, tmp_path: Path) -> None:
        """A store may contain a symlink to a session directory. Whatever the
        first poll decides, the warm polls must decide identically — the point
        being that the fast path introduces no divergence of its own."""
        target = _session(tmp_path, "a" * 12, stamp=1000.0)
        _session(tmp_path, "b" * 12, origin="subagent", stamp=2000.0)
        link = tmp_path / "sessions" / ("c" * 12)
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:  # pragma: no cover - platforms without symlink permission
            import pytest

            pytest.skip("symlinks unavailable")

        first = _recent_sessions_with_origin(tmp_path)
        for _ in range(3):
            assert _recent_sessions_with_origin(tmp_path) == first

    def test_an_unknown_cache_version_rebuilds_rather_than_misreading(self, tmp_path: Path) -> None:
        """The migration path for the added ``ino`` field.

        A cache written by an older version has no inode to qualify anything
        with, so it is discarded wholesale — which the loader already did for
        any unknown version. Asserted end to end: the listing is right and the
        rewritten file carries the current version.
        """
        from local_operator import resume as resume_mod

        _session(tmp_path, "a" * 12, stamp=1000.0)
        _session(tmp_path, "b" * 12, origin="subagent", stamp=2000.0)
        _recent_sessions_with_origin(tmp_path)

        cache = resume_mod.origin_cache_path(tmp_path)
        stale = json.loads(cache.read_text(encoding="utf-8"))
        stale["version"] = resume_mod.ORIGIN_CACHE_VERSION - 1
        for entry in stale["entries"].values():
            entry.pop("ino", None)
        cache.write_text(json.dumps(stale), encoding="utf-8")

        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]
        rebuilt = json.loads(cache.read_text(encoding="utf-8"))
        assert rebuilt["version"] == resume_mod.ORIGIN_CACHE_VERSION
        assert all("ino" in entry for entry in rebuilt["entries"].values())

    def test_a_store_past_the_scan_limit_still_lists_identically(self, tmp_path: Path) -> None:
        """``CATALOG_SCAN_LIMIT`` caps the PAGE, never the scan.

        With more user sessions than the cap, the scan must still return all of
        them (``/resume`` shows the whole store) while ``load_catalog`` shows a
        capped, correctly ordered prefix — and both must be stable once the fast
        path is armed.
        """
        from local_operator.session.catalog import CATALOG_SCAN_LIMIT

        users = CATALOG_SCAN_LIMIT + 50
        for index in range(users):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(300):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0)

        first = [row[0] for row in _recent_sessions_with_origin(tmp_path)]
        assert len(first) == users
        warm = [row[0] for row in _recent_sessions_with_origin(tmp_path)]
        assert warm == first
        page = load_catalog(tmp_path)
        assert len(page) == CATALOG_SCAN_LIMIT
        assert [entry.id for entry in load_catalog(tmp_path)] == [entry.id for entry in page]

    def test_resume_and_the_sidebar_select_the_same_sessions(self, tmp_path: Path) -> None:
        """The invariant the whole change is measured against: both surfaces
        must SELECT the same sessions, because they share one scan.

        Set equality, not order equality — the two deliberately order
        differently and always have. ``_recent_sessions_with_origin`` ranks by
        the activity clock, while the sidebar re-ranks by ``CatalogEntry.rank``
        (``tier, wake_rank, -birth, id``), which is birth order inside a tier.
        Asserting a prefix relationship here would pin a coincidence rather
        than the contract, and would fail on any store where creation order and
        activity order differ.

        What must never happen is the two ranging over different SETS: the
        hidden-skip changes visibility, and a session the picker offers but the
        sidebar cannot show (or the reverse) is the divergence this pins."""
        for index in range(20):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(40):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0)
        _recent_sessions_with_origin(tmp_path)
        _recent_sessions_with_origin(tmp_path)

        picker = {row[0] for row in _recent_sessions_with_origin(tmp_path)}
        sidebar = {entry.id for entry in load_catalog(tmp_path)}
        assert sidebar == picker
        assert len(picker) == 20, "every subagent session must stay hidden from both"


class TestTheRevalidationWindow:
    """``REVALIDATE_WINDOW_S``: the store-side bound that makes a one-shot
    caller's FIRST scan cheap without giving up the repair.

    The epoch bounds staleness per PROCESS — its counter only moves when that
    process polls, which is right for a sidebar and impossible for a one-shot
    CLI, whose single scan is always a cold start under that rule and so is
    always revalidating (measured on a 15k-directory store: 17,820 syscalls per
    invocation against the 4,220 an armed scan pays). The stamp converts the
    SAME bound to wall-clock: a completed revalidation writes
    ``revalidated_at`` beside the verdicts it describes, and a first scan arms
    when that stamp is fresh and revalidates when it is not. These cells pin
    both answers, both sides of the boundary, and every failure mode's fallback
    to the conservative one.
    """

    def test_a_fresh_stamp_arms_where_an_expired_one_revalidates(self, tmp_path: Path) -> None:
        """The one-shot caller's cost, counted on ONE store: only the stamp moves.

        Six hidden directories and one user session, so the two answers differ
        by exactly the marker stats the skip suppresses — the number a CLI
        invocation pays per hidden directory today and stops paying inside the
        window. The base seven are the one user session's own checks: its own
        marker probe, the archived-index probe, the temporary-chat mark probe
        (``temporary.is_marked_path``, one failed stat per user row), and its
        FOUR activity files (transcript, inbox, and the two transcript-archive
        names that joined ``retention._ACTIVITY_FILES`` with transcript
        compression). The final
        +1 is the save's own ``is_dir`` probe on an existing cache directory,
        paid by any scan that writes.

        RUN THIS ON AN ISOLATED ``HOME``. The root ``conftest.py``'s real-store
        guard wraps ``os.replace`` and resolves both paths on every call — four
        extra stats on the cache save — but only while the operator's real store
        exists for it to guard. Measured on this host: the same branch reports 17
        here and 13 under ``env -i HOME=<mktemp>`` (CI's shape, and the shape the
        numbers above describe). The delta is identical on ``origin/main``'s base,
        so it is the harness and not this scan; do NOT raise the numbers for it.
        """
        from local_operator import resume as resume_mod

        for index in range(6):
            _session(tmp_path, f"h{index:011x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "a" * 12, stamp=2000.0)
        _recent_sessions_with_origin(tmp_path)  # cold start: revalidates AND stamps

        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        with _counting() as armed:
            _recent_sessions_with_origin(tmp_path)

        _expire_window(tmp_path)
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        with _counting() as revalidating:
            _recent_sessions_with_origin(tmp_path)

        assert armed.counts["scandir"] == revalidating.counts["scandir"] == 1
        # +1 constant stat for ``_ORIGIN_CACHE`` validating ``origin-verdicts.json``
        # before skipping JSON open/read/parse.
        assert armed.counts["stat"] == 7 + 1
        assert revalidating.counts["stat"] == 7 + 1 + 6 + 1

    def test_the_boundary_is_the_window_and_future_stamps_are_distrusted(
        self, tmp_path: Path
    ) -> None:
        """The window's arithmetic, both sides, without a filesystem or a clock.

        ``now`` is injectable for exactly this: the boundary is the subject.
        "Inside the window, in the past" is the ONLY answer that arms; the
        boundary instant itself is already expired, and a NEGATIVE age (a stamp
        in the future, i.e. the clock moved backward) is distrusted rather than
        served so a skew costs one redundant scan instead of freezing a stale
        verdict for as long as the skew lasts.
        """
        from local_operator import resume as resume_mod

        stamp = 1_000_000.0
        window = resume_mod.REVALIDATE_WINDOW_S
        assert not resume_mod._revalidation_is_due(stamp, now=stamp)
        assert not resume_mod._revalidation_is_due(stamp, now=stamp + window - 0.5)
        assert resume_mod._revalidation_is_due(stamp, now=stamp + window)
        assert resume_mod._revalidation_is_due(stamp, now=stamp + window + 60)
        assert resume_mod._revalidation_is_due(stamp, now=stamp - 1)
        assert resume_mod._revalidation_is_due(None)

    def test_a_stamp_less_or_corrupt_cache_reads_as_absent(self, tmp_path: Path) -> None:
        """Every unreadable shape degrades to ``({}, None)`` — never a raise,
        never a fabricated freshness. ``None`` then means revalidate, which is
        exactly the pre-stamp cold-start behaviour a cache like this got
        before the window existed.
        """
        from local_operator import resume as resume_mod

        cache = resume_mod.origin_cache_path(tmp_path)
        cache.parent.mkdir(parents=True, exist_ok=True)

        assert resume_mod._load_origin_cache(cache) == ({}, None)  # absent

        cache.write_text("{ not json", encoding="utf-8")
        assert resume_mod._load_origin_cache(cache) == ({}, None)  # corrupt

        cache.write_text(
            json.dumps(
                {
                    "version": resume_mod.ORIGIN_CACHE_VERSION,
                    "entries": {"x": {}},
                    "revalidated_at": "soon",
                }
            ),
            encoding="utf-8",
        )
        assert resume_mod._load_origin_cache(cache) == ({"x": {}}, None)  # wrong type

        cache.write_text(
            json.dumps({"version": resume_mod.ORIGIN_CACHE_VERSION, "entries": {"x": {}}}),
            encoding="utf-8",
        )
        entries, stamp = resume_mod._load_origin_cache(cache)
        assert entries == {"x": {}} and stamp is None, "an older-format file is stamp-less"

    def test_a_cache_that_cannot_be_written_degrades_to_revalidating(self, tmp_path: Path) -> None:
        """The unwritable-cache failure mode, end to end: a FILE sits where the
        cache DIRECTORY belongs, so the save swallows its ``OSError`` and the
        listing still answers — and the next process is conservative, because
        no stamp ever landed. (The save must also never raise here: it swallows
        ``OSError`` for exactly this shape.)
        """
        from local_operator import resume as resume_mod

        for index in range(3):
            _session(tmp_path, f"h{index:011x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "a" * 12, stamp=2000.0)
        (tmp_path / "cache").write_text("a file where the cache dir belongs", encoding="utf-8")

        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["a" * 12]
        assert resume_mod._load_origin_cache(tmp_path / "cache" / "origin-verdicts.json") == (
            {},
            None,
        )

    def test_a_forced_revalidation_ignores_a_fresh_stamp_and_refreshes_it(
        self, tmp_path: Path
    ) -> None:
        """The forced callers (``session.cleanup``) are unchanged by the
        window: ``revalidate=True`` takes the slow path even though a fresh
        stamp would have armed the skip, and completing it moves the stamp
        forward (visible here because the stamp starts inside the window but
        not at "now").
        """
        from local_operator import resume as resume_mod

        for index in range(6):
            _session(tmp_path, f"h{index:011x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "a" * 12, stamp=2000.0)
        _recent_sessions_with_origin(tmp_path)

        cache = resume_mod.origin_cache_path(tmp_path)
        document = json.loads(cache.read_text(encoding="utf-8"))
        document["revalidated_at"] = time.time() - 200  # fresh, but not "just now"
        cache.write_text(json.dumps(document), encoding="utf-8")

        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        with _counting() as armed:
            _recent_sessions_with_origin(tmp_path)
        # +1 constant stat for ``_ORIGIN_CACHE`` validating ``origin-verdicts.json``.
        assert armed.counts["stat"] == 7 + 1, "the window is honoured: the skip stays armed"

        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        with _counting() as forced:
            _recent_sessions_with_origin(tmp_path, None, revalidate=True)
        assert forced.counts["stat"] == 7 + 1 + 6 + 1, "forced: the slow path regardless"

        refreshed = json.loads(cache.read_text(encoding="utf-8"))["revalidated_at"]
        assert time.time() - refreshed < 5, "a completed revalidation moves the stamp"

    def test_the_in_process_epoch_revalidates_regardless_of_a_fresh_stamp(
        self, tmp_path: Path
    ) -> None:
        """The window answers only the PROCESS-FIRST scan; the epoch keeps its
        own schedule. Scan #150 of a live process revalidates whatever the
        stamp says — the in-process bound and the wall-clock one are
        independent repairs, and neither may be dropped.
        """
        from local_operator import resume as resume_mod

        for index in range(6):
            _session(tmp_path, f"h{index:011x}", origin="subagent", stamp=1000.0)
        _session(tmp_path, "a" * 12, stamp=2000.0)
        _recent_sessions_with_origin(tmp_path)  # stamp: fresh

        resume_mod._SCAN_COUNT[str(tmp_path)] = resume_mod.REVALIDATE_EVERY
        with _counting() as epoch:
            _recent_sessions_with_origin(tmp_path)
        # +1 constant stat for ``_ORIGIN_CACHE`` validating ``origin-verdicts.json``.
        assert epoch.counts["stat"] == 7 + 1 + 6 + 1

    def test_an_armed_write_preserves_the_stamp(self, tmp_path: Path) -> None:
        """A write an ARMED scan makes — the entry set moved, a new session
        appeared — must not refresh the stamp: only a completed revalidation
        may claim fresher verdicts. Otherwise a busy store's churn would
        postpone the revalidation forever, and the repair bound would stop
        being a bound.
        """
        from local_operator import resume as resume_mod

        _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        _recent_sessions_with_origin(tmp_path)
        cache = resume_mod.origin_cache_path(tmp_path)
        before = json.loads(cache.read_text(encoding="utf-8"))["revalidated_at"]

        _session(tmp_path, "b" * 12, stamp=3000.0)  # the entry set changed
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        assert [row[0] for row in _recent_sessions_with_origin(tmp_path)] == ["b" * 12]

        after = json.loads(cache.read_text(encoding="utf-8"))["revalidated_at"]
        assert after == before, "an armed write must carry the loaded stamp through"

    def test_the_stamp_write_never_creates_the_cache(self, tmp_path: Path) -> None:
        """A READ PATH MAY NOT CREATE THE VERDICT CACHE, and the stamp write is
        the write that could: on a store with no cache and nothing to persist
        the pre-stamp scan wrote nothing, and a stamp refresh must not change
        that (CI, the ``desktop-reads-create-nothing`` job: a mere stamp
        refresh created ``cache/`` and ``cache/origin-verdicts.json`` on a
        fresh root, and the desktop's read-route guard caught it).

        Both halves are pinned: a scan with no entries creates NOTHING, and a
        stamp-only refresh leaves the cache directory's NAME SET unchanged
        (the refresh is an in-place rewrite, never a new file).
        """
        from local_operator import resume as resume_mod

        # No session directories at all: no entries to persist, so the
        # entries-changed write cannot fire and the read must write nothing.
        (tmp_path / "sessions").mkdir()
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        _recent_sessions_with_origin(tmp_path)
        assert not (tmp_path / "cache").exists(), "a read created the cache plane"

        # With entries the cache legitimately comes into being (the write the
        # cache has always made); a later STAMP-ONLY refresh must add no names.
        _session(tmp_path, "a" * 12, origin="subagent", stamp=1000.0)
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        _recent_sessions_with_origin(tmp_path)
        cache_dir = resume_mod.origin_cache_path(tmp_path).parent
        assert sorted(path.name for path in cache_dir.iterdir()) == [resume_mod.ORIGIN_CACHE_NAME]

        _expire_window(tmp_path)
        resume_mod._SCAN_COUNT.pop(str(tmp_path), None)
        _recent_sessions_with_origin(tmp_path)  # stamp-only refresh, in place
        assert sorted(path.name for path in cache_dir.iterdir()) == [
            resume_mod.ORIGIN_CACHE_NAME
        ], "a stamp refresh added a name"


def test_a_live_exec_record_labels_its_row_as_an_exec_run(tmp_path) -> None:
    """``kind`` reaches the row from the RECORD, through the real scan.

    The picker's tag is only as honest as this plumbing: it reads
    ``SessionRow.kind``, which nothing but ``decorate_rows`` sets. Asserted
    against a published record and the real ``registry.scan`` rather than a
    hand-built row, because the defect this guards is the two disagreeing.
    """
    from local_operator.resume import SessionRow
    from local_operator.session.catalog import decorate_rows
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    (tmp_path / "run" / "mobile").mkdir(parents=True)
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="exec",
            session_id="bbbbbbbbbbbb",
            conversation_name="nightly audit",
            cwd=str(tmp_path),
            model_label="p/m",
            control_port=1234,
            control_key="k",
            detached=True,
        ),
        tmp_path,
    )
    rows = [
        SessionRow(id="bbbbbbbbbbbb", mtime=0.0, name="nightly audit"),
        SessionRow(id="cccccccccccc", mtime=0.0, name="no record at all"),
    ]
    by_id = {row.id: row for row in decorate_rows(tmp_path, rows)}
    assert by_id["bbbbbbbbbbbb"].kind == "exec"
    assert by_id["bbbbbbbbbbbb"].live_state == "idle"
    # A row with no live record must not inherit a kind from anywhere.
    assert by_id["cccccccccccc"].kind == ""


def test_decorate_rows_counts_monitors_and_their_dormancy(tmp_path) -> None:
    """The monitors index is read once for the whole list, like the wake one
    (design §12): the count rides the row, and ``stopped_at`` — the store's own
    ``is_held`` marker — is what makes it DORMANT rather than simply absent."""
    from local_operator.monitors.store import write_entry as write_monitors
    from local_operator.resume import SessionRow
    from local_operator.session.catalog import decorate_rows

    monitor = {"id": "m1", "name": "watch", "tool": "bash", "every_ms": 60_000}
    write_monitors(tmp_path, "aaaaaaaaaaaa", cwd="/w", monitors=[monitor])
    write_monitors(
        tmp_path,
        "bbbbbbbbbbbb",
        cwd="/w",
        monitors=[monitor],
        preserve={"stopped_at": 1234},
    )

    rows = [
        SessionRow(id="aaaaaaaaaaaa", mtime=0.0, name="armed"),
        SessionRow(id="bbbbbbbbbbbb", mtime=0.0, name="dormant"),
        SessionRow(id="cccccccccccc", mtime=0.0, name="no monitors"),
    ]
    by_id = {row.id: row for row in decorate_rows(tmp_path, rows)}

    assert by_id["aaaaaaaaaaaa"].monitors == 1
    assert by_id["aaaaaaaaaaaa"].monitors_dormant is False
    assert by_id["bbbbbbbbbbbb"].monitors == 1
    assert by_id["bbbbbbbbbbbb"].monitors_dormant is True
    assert by_id["cccccccccccc"].monitors == 0


def test_an_idle_exec_row_says_what_it_is_instead_of_ready(tmp_path) -> None:
    """The words and the glyph may not disagree.

    ``CatalogEntry.status`` mirrors ``row_state_mark``'s precedence exactly, so
    the kind is allowed to speak only at the ``idle`` rung — a BUSY exec run
    still reports "Working", because what it is doing outranks what kind it is.
    """
    from local_operator.resume import SessionRow
    from local_operator.session.catalog import CatalogEntry

    idle = CatalogEntry(SessionRow("b", 0.0, "audit", live_state="idle", kind="exec"))
    busy = CatalogEntry(SessionRow("c", 0.0, "audit", live_state="busy", kind="exec"))
    mine = CatalogEntry(SessionRow("d", 0.0, "mine", live_state="idle"))
    assert idle.status == "Running headless (exec)"
    assert busy.status == "Working"
    assert mine.status == "Ready"


class TestTheSubagentLayerIsOptIn:
    """The sidebar's ⌥ layer: hidden subagent runs, listed without becoming rows.

    Two properties are load-bearing here and both were measured before this
    layer was written.

    SUB ROWS MUST NOT BE ORDINARY ROWS. ``CatalogEntry.active`` is
    ``pending or unseen or live_state``, and the attention store keys on
    conversation identity — which answers for subagent ids too, with 45% of real
    subagent directories carrying an unseen receipt. A sub row routed through
    ``decorate_rows`` and the attention comprehension therefore comes out
    ``active=True`` and sections into Active Sessions, ABOVE the user's own
    work. There is no filter inside that path that avoids it, so sub rows are
    built by hand outside ``rows`` and rejoin at the single ``rank_entries``
    call. ``test_a_sub_row_is_never_active`` is that guard.

    MAINS AND SUBS HYDRATE IN ONE CALL. ``cached_session_rows`` ends
    ``_ROW_CACHE.clear(); _ROW_CACHE.update(fresh)``, so a second call evicts
    the first call's rows — a warm 2.0 ms poll becomes 12.2 ms, a 6x regression
    on the hottest path the sidebar has.
    ``test_the_hydration_cache_is_not_evicted_by_the_layer`` is that guard.

    And the whole layer is opt-in: with the flag off this function must issue
    exactly the syscalls it issued before it existed.
    """

    def test_the_flag_off_is_byte_identical_to_today(self, tmp_path: Path) -> None:
        """The default path may not pay for a feature it is not using."""
        for index in range(6):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(20):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)
        load_catalog(tmp_path)  # warm every cache

        with _counting() as implicit:
            bare = [entry.id for entry in load_catalog(tmp_path)]
        with _counting() as explicit:
            flagged = [entry.id for entry in load_catalog(tmp_path, include_subagents=False)]

        assert bare == flagged
        assert explicit.total == implicit.total

    def test_the_layer_appends_hidden_rows_when_it_is_on(self, tmp_path: Path) -> None:
        for index in range(3):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(5):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        entries = load_catalog(tmp_path, include_subagents=True)
        assert len(entries) == 8
        assert sum(1 for entry in entries if entry.subagent) == 5
        assert {entry.id for entry in entries if not entry.subagent} == {
            f"user{index:08x}" for index in range(3)
        }

    def test_the_layer_is_capped(self, tmp_path: Path) -> None:
        """The layer answers "what just ran", so it is capped rather than paged."""
        from local_operator.session.catalog import SUBAGENT_LAYER_CAP

        _session(tmp_path, "user00000000", stamp=1000.0)
        for index in range(SUBAGENT_LAYER_CAP + 10):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        entries = load_catalog(tmp_path, include_subagents=True)
        assert sum(1 for entry in entries if entry.subagent) == SUBAGENT_LAYER_CAP

    def test_the_layer_is_newest_first(self, tmp_path: Path) -> None:
        """``rank``'s third key is ``-created_at``, so every sub row must have
        its creation time STAMPED. A row left at the 0.0 default ties with every
        other one and falls through to the id tie-break, silently reversing the
        order the user is promised."""
        from local_operator.session.catalog import SUBAGENT_LAYER_CAP

        for index in range(SUBAGENT_LAYER_CAP + 5):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        entries = [e for e in load_catalog(tmp_path, include_subagents=True) if e.subagent]
        stamps = [entry.row.created_at for entry in entries]
        assert stamps == sorted(stamps, reverse=True)
        newest = f"sub{SUBAGENT_LAYER_CAP + 4:09x}"
        assert newest in {entry.id for entry in entries}
        assert f"sub{0:09x}" not in {entry.id for entry in entries}

    def test_a_sub_row_is_never_active(self, tmp_path: Path) -> None:
        """THE SECTIONING GUARD. This directory looks like 45% of the real
        subagent population: it carries an unseen attention receipt. Routed
        through the ordinary row path it would come out ``active=True`` and sort
        above the user's own sessions, which is the blocker this layer is shaped
        around."""
        import uuid

        from local_operator.session.attention import (
            AttentionStore,
            conversation_identity,
        )

        _session(tmp_path, "user00000000", stamp=1000.0)
        directory = _session(tmp_path, "sub000000001", origin="subagent", stamp=900.0)
        store = AttentionStore(tmp_path / "attention.db")
        # A real token: the store parses it as a UUID.
        store.publish(conversation_identity(directory), str(uuid.uuid4()), "anchor-1", "complete")
        # The receipt really is unseen, or this test proves nothing.
        assert store.state(conversation_identity(directory))["unseen"] is True

        entry = next(
            e for e in load_catalog(tmp_path, include_subagents=True) if e.id == "sub000000001"
        )
        assert entry.subagent is True
        assert entry.active is False
        assert entry.unseen is False
        assert entry.completion_kind == ""
        assert entry.completion_token == ""
        assert entry.anchor_id == ""
        assert entry.row.live_state == ""
        assert entry.row.pending is None
        assert entry.row.wakes == 0

    def test_a_sub_row_carries_its_role_and_label(self, tmp_path: Path) -> None:
        directory = tmp_path / "sessions" / "sub000000001"
        _session(tmp_path, "sub000000001", origin="subagent", stamp=900.0)
        (directory / "origin.json").write_text(
            json.dumps({"origin": "subagent", "agent": "reviewer", "label": "round 2"}),
            encoding="utf-8",
        )

        entry = next(e for e in load_catalog(tmp_path, include_subagents=True) if e.subagent)
        assert entry.agent == "reviewer"
        assert entry.label == "round 2"
        assert entry.sub_title == "round 2 · reviewer"

    def test_a_sub_row_keeps_its_marker_fields_through_hydration(self, tmp_path: Path) -> None:
        """The hydration pass rebuilds ``entry.row``; it must not drop the
        entry's own fields on the way."""
        from local_operator.resume import write_session_title

        directory = _session(tmp_path, "sub000000001", origin="subagent", stamp=900.0)
        (directory / "origin.json").write_text(
            json.dumps({"origin": "subagent", "agent": "qa", "label": "smoke"}),
            encoding="utf-8",
        )
        # Through the real naming path, so the name resolves the way the picker
        # and the sidebar resolve it rather than through a hand-written sidecar.
        write_session_title(directory, "a real name", user_set=False, past_names=[])

        entry = next(e for e in load_catalog(tmp_path, include_subagents=True) if e.subagent)
        # A name proves it went through `cached_session_rows` rather than
        # keeping the empty placeholder its hand-built row started with.
        assert entry.row.name == "a real name"
        assert entry.subagent is True
        assert entry.agent == "qa"
        assert entry.label == "smoke"

    def test_a_corrupt_origin_marker_degrades_to_the_session_name(self, tmp_path: Path) -> None:
        """A marker is best-effort: it may cost the row its role and label,
        never the row."""
        broken = _session(tmp_path, "sub000000001", origin="subagent", stamp=900.0)
        (broken / "origin.json").write_text("{not json", encoding="utf-8")
        empty = _session(tmp_path, "sub000000002", origin="subagent", stamp=800.0)
        (empty / "origin.json").write_text("{}", encoding="utf-8")

        entries = {entry.id: entry for entry in load_catalog(tmp_path, include_subagents=True)}
        assert {"sub000000001", "sub000000002"} <= set(entries)
        for session_id in ("sub000000001", "sub000000002"):
            entry = entries[session_id]
            assert entry.agent == ""
            assert entry.label == ""
            assert entry.sub_title == entry.row.name

    def test_a_pinned_hidden_id_is_hydrated_with_the_layer_off(self, tmp_path: Path) -> None:
        """A pin outranks the layer switch: pinning a subagent run and then
        turning the layer off must not make the pin render as nothing."""
        _session(tmp_path, "user00000000", stamp=1000.0)
        for index in range(3):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        entries = load_catalog(tmp_path, pinned_hidden_ids=["sub000000001"])
        by_id = {entry.id: entry for entry in entries}
        assert by_id["sub000000001"].subagent is True
        assert "sub000000000" not in by_id
        assert "sub000000002" not in by_id

    def test_a_pinned_hidden_id_beyond_the_cap_is_still_hydrated(self, tmp_path: Path) -> None:
        """Pins are exempt from the cap, or a pin to an old run would resolve to
        nothing the moment 40 newer runs existed."""
        from local_operator.session.catalog import SUBAGENT_LAYER_CAP

        for index in range(SUBAGENT_LAYER_CAP + 5):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)
        oldest = f"sub{0:09x}"

        entries = load_catalog(tmp_path, include_subagents=True, pinned_hidden_ids=[oldest])
        subs = [entry for entry in entries if entry.subagent]
        assert oldest in {entry.id for entry in subs}
        assert len(subs) == SUBAGENT_LAYER_CAP + 1

    def test_a_pinned_id_that_is_not_hidden_costs_nothing(self, tmp_path: Path) -> None:
        """A visible session is already in the listing; pinning it must not add
        a second copy through the hidden path."""
        for index in range(3):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        load_catalog(tmp_path)

        plain = [entry.id for entry in load_catalog(tmp_path)]
        pinned = [entry.id for entry in load_catalog(tmp_path, pinned_hidden_ids=["user00000001"])]
        assert pinned == plain
        assert len(pinned) == len(set(pinned))

    def test_the_hydration_cache_is_not_evicted_by_the_layer(self, tmp_path: Path) -> None:
        """THE CACHE GUARD. ``cached_session_rows`` ends with
        ``_ROW_CACHE.clear(); _ROW_CACHE.update(fresh)``, so hydrating mains and
        subs in TWO calls leaves only the second call's rows cached and the
        next poll rebuilds the rest from disk — measured 2.0 ms warm against
        12.2 ms cache-wiped. Both populations must go through ONE call with a
        concatenated candidate list.

        Every fixture directory here carries a transcript deliberately, not
        decoratively: ``_ROW_CACHE`` is written only when ``_row_stat_key``
        succeeds, and the layer itself drops a hidden name whose transcript stat
        raises. Bare directories would produce a cache of 10 and zero sub rows —
        a fixture failure wearing the costume of the bug this guards. The sub
        count is asserted alongside so the two are distinguishable at a glance.
        """
        from local_operator.session.catalog import _ROW_CACHE

        _ROW_CACHE.clear()
        for index in range(10):
            _session(tmp_path, f"user{index:08x}", transcript="{}\n", stamp=1000.0 + index)
        for index in range(10):
            _session(
                tmp_path,
                f"sub{index:09x}",
                transcript="{}\n",
                origin="subagent",
                stamp=500.0 + index,
            )

        entries = load_catalog(tmp_path, include_subagents=True)
        assert sum(1 for entry in entries if entry.subagent) == 10, "fixture: no sub rows built"
        assert len(_ROW_CACHE) == 20, "a second cached_session_rows call evicted the first's rows"

        # And the warm poll agrees with the cold one.
        assert [entry.id for entry in load_catalog(tmp_path, include_subagents=True)] == [
            entry.id for entry in entries
        ]

    def test_the_layer_competes_for_the_page_on_a_full_store(self, tmp_path: Path) -> None:
        """A KNOWN, ACCEPTED trade-off, pinned so the next reader can tell it was
        decided rather than missed.

        ``[:limit]`` applies to the COMBINED list, so a store with more than
        ~160 visible sessions cannot fit both populations in
        ``CATALOG_SCAN_LIMIT``. Sub rows do not lose that race: their
        ``session_category`` inputs are all falsy by construction, so they share
        a tier with a cold visible row and the tie-break is ``-created_at``,
        where recent subagent runs win. What gets pushed past the slice is
        therefore the user's OLDEST COLD sessions — never an active row, which
        ranks above the whole contest.

        Raising the limit would restore the per-poll row-building cost
        ``CATALOG_SCAN_LIMIT``'s comment exists to document removing, so the
        trade is taken deliberately: the layer is opt-in, the rows at stake are
        past rank 160, and ``/resume`` — the surface for finding an old session
        — does not go through ``load_catalog`` at all.
        """
        from local_operator.session.catalog import (
            CATALOG_SCAN_LIMIT,
            SUBAGENT_LAYER_CAP,
        )

        # Just under the cap, so the store fits ENTIRELY with the layer off and
        # the rows that vanish can only be the ones the layer displaced.
        visible = CATALOG_SCAN_LIMIT - 10
        # Visible sessions carry the OLDER creation stamps; `created_at` is
        # written explicitly rather than left to the filesystem birthtime, which
        # macOS has and Linux does not — on CI every row would otherwise tie at
        # 0.0 and rank by session id, testing the tie-break instead of the order.
        for index in range(visible):
            directory = _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
            (directory / "created_at.json").write_text(str(1000.0 + index), encoding="utf-8")
        oldest_visible = "user00000000"
        for index in range(SUBAGENT_LAYER_CAP):
            directory = _session(
                tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index
            )
            # Subagent runs are RECENT, which is what wins them the tie-break.
            (directory / "created_at.json").write_text(str(9000.0 + index), encoding="utf-8")

        # With the layer off the whole store fits and nothing is displaced.
        assert oldest_visible in {entry.id for entry in load_catalog(tmp_path)}

        entries = load_catalog(tmp_path, include_subagents=True)
        assert len(entries) == CATALOG_SCAN_LIMIT
        subs = [entry for entry in entries if entry.subagent]
        assert len(subs) == SUBAGENT_LAYER_CAP, "sub rows must not be what falls off the end"
        assert len(entries) - len(subs) == CATALOG_SCAN_LIMIT - SUBAGENT_LAYER_CAP
        # The user's oldest sessions are precisely what the layer displaced.
        surviving = {entry.id for entry in entries}
        assert oldest_visible not in surviving
        displaced = visible + SUBAGENT_LAYER_CAP - CATALOG_SCAN_LIMIT
        for index in range(displaced):
            assert f"user{index:08x}" not in surviving
        assert f"user{displaced:08x}" in surviving

    def test_subagent_population_counts_the_hidden_store(self, tmp_path: Path) -> None:
        from local_operator.session.catalog import subagent_population

        for index in range(4):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(7):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        assert subagent_population(tmp_path) == 7

    def test_the_layer_does_not_reach_the_deletion_authority(self, tmp_path: Path) -> None:
        """THE STRUCTURAL GUARANTEE. ``session.cleanup`` DELETES, and it decides
        what to protect from ``recent_sessions(..., revalidate=True)`` rather
        than from ``load_catalog``. It takes no layer flag and cannot be given
        one, so sub rows are structurally unable to reach it — asserted here so
        a future refactor that routes cleanup through the catalog fails loudly
        instead of quietly counting subagent runs against the user's guard.
        """
        from local_operator.session.cleanup import _picker_rows

        for index in range(2):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index)
        for index in range(5):
            _session(tmp_path, f"sub{index:09x}", origin="subagent", stamp=500.0 + index)

        assert set(_picker_rows(tmp_path)) == {"user00000000", "user00000001"}


class TestAPinnedConversationSurvivesThePage:
    """``pinned_off_page``: the desktop half of the promise #1200 made to the TUI.

    The page is a RECENCY window. A pin is a durable statement by the user about
    a specific conversation, so on a store larger than the client's page — on the
    reporting machine, 5,267 sessions against a 500-row page, i.e. the ordinary
    case rather than an edge one — the row a pinned section must draw is exactly
    the row the window removes. The TUI has kept such a pin resolvable since
    #1200 (``pinned_hidden_ids``); these tests pin the visible-session half, which
    is a different axis: a hidden id is never built, while an off-page id IS built
    and used to be discarded by the slice.
    """

    def test_a_pinned_id_beyond_the_page_comes_back_appended_and_named(
        self, tmp_path: Path
    ) -> None:
        """From ``ranked[limit:]``, appended, and hydrated by the SAME single
        ``cached_session_rows`` call that names the page — so it carries the name
        the page would have given it, not the empty placeholder a hand-built row
        starts with."""
        from local_operator.resume import write_session_title

        for index in range(4):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index, created=1000.0 + index)
        oldest = "user00000000"
        write_session_title(
            tmp_path / "sessions" / oldest, "Older pin", user_set=False, past_names=[]
        )

        plain = load_catalog(tmp_path, limit=2)
        pinned = load_catalog(tmp_path, limit=2, pinned_off_page=[oldest])

        # The page itself is untouched, and the extra is appended after it.
        assert [entry.id for entry in pinned[:2]] == [entry.id for entry in plain]
        assert [entry.id for entry in pinned[2:]] == [oldest]
        assert pinned[2].row.name == "Older pin"

    def test_without_the_parameter_the_same_id_stays_out(self, tmp_path: Path) -> None:
        """The unpinned case, so the assertion above is about the parameter
        rather than about the ranking happening to include it."""
        for index in range(4):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index, created=1000.0 + index)

        entries = load_catalog(tmp_path, limit=2)

        assert [entry.id for entry in entries] == ["user00000003", "user00000002"]
        assert "user00000000" not in {entry.id for entry in entries}

    def test_the_extras_keep_the_ranking_s_own_order(self, tmp_path: Path) -> None:
        """No re-sort, no pin-recency order, and not the caller's own list order
        either: the appended rows come back in the RANKING's order, which is what
        the page's rows use and what the TUI's `★ Pinned` section draws. A second
        ordering here would make the app and the TUI present one list two ways.

        The parameter is passed in the REVERSE of rank order on purpose: if this
        function ordered the extras by the sequence it was handed — the shape a
        caller-driven or pin-recency order would take — the assertion fails.
        """
        for index in range(5):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index, created=1000.0 + index)

        entries = load_catalog(tmp_path, limit=2, pinned_off_page=["user00000002", "user00000000"])

        assert [entry.id for entry in entries] == [
            "user00000004",
            "user00000003",
            "user00000002",
            "user00000000",
        ]

    def test_a_pinned_id_inside_the_page_is_not_duplicated(self, tmp_path: Path) -> None:
        """A pin on a conversation the page already carries must not buy it a
        second row: the extras are ``ranked[limit:]``, not "everything pinned"."""
        for index in range(4):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index, created=1000.0 + index)

        entries = load_catalog(tmp_path, limit=2, pinned_off_page=["user00000003"])
        ids = [entry.id for entry in entries]

        assert ids == ["user00000003", "user00000002"]
        assert len(ids) == len(set(ids))

    def test_an_id_the_store_cannot_resolve_is_simply_absent(self, tmp_path: Path) -> None:
        """A deleted directory, a hidden (delegated) run — the layer is off, so
        it never reaches ``candidates`` — and an id that was never a session all
        resolve to nothing. The caller asked for a row it would like to render,
        not for a promise this store cannot keep, and a pin on a delegated run
        deliberately has no row here (design §9.2)."""
        for index in range(3):
            _session(tmp_path, f"user{index:08x}", stamp=1000.0 + index, created=1000.0 + index)
        _session(tmp_path, "sub000000001", origin="subagent", stamp=500.0, created=500.0)

        entries = load_catalog(
            tmp_path,
            limit=2,
            pinned_off_page=["aaaaaaaaaaaa", "sub000000001", "user00000000"],
        )

        assert [entry.id for entry in entries] == ["user00000002", "user00000001", "user00000000"]

    def test_the_extras_do_not_evict_the_page_from_the_hydration_cache(
        self, tmp_path: Path
    ) -> None:
        """THE CACHE GUARD, for the path that could so easily break it.

        ``cached_session_rows`` ends with ``_ROW_CACHE.clear(); update(fresh)``,
        so resolving the extras with a SECOND call would leave only their rows
        cached and make the next poll re-read every page row from disk — the
        measured 2.0 ms-vs-12.2 ms penalty the layer's own test documents. One
        call with a concatenated candidate list is what keeps that from
        happening, and the page's presence in the cache is the observable.
        """
        from local_operator.session.catalog import _ROW_CACHE

        _ROW_CACHE.clear()
        for index in range(4):
            _session(
                tmp_path,
                f"user{index:08x}",
                transcript="{}\n",
                stamp=1000.0 + index,
                created=1000.0 + index,
            )

        entries = load_catalog(tmp_path, limit=2, pinned_off_page=["user00000000"])

        assert len(entries) == 3, "fixture: no extra was built"
        assert len(_ROW_CACHE) == 3, "the extras evicted the page rows from the cache"

    def test_scoped_page_does_not_wipe_main_sidebar_rows_from_row_cache(
        self, tmp_path: Path
    ) -> None:
        """Bounded LRU ``_ROW_CACHE`` retains main sidebar rows when a scoped view loads."""
        from local_operator.resume import write_session_attachment
        from local_operator.session.catalog import _ROW_CACHE

        _ROW_CACHE.clear()
        for index in range(6):
            sid = f"main{index:08x}"
            _session(tmp_path, sid, transcript="{}\n", stamp=1000.0 + index, created=1000.0 + index)
        for index in range(2):
            sid = f"team{index:08x}"
            _session(tmp_path, sid, transcript="{}\n", stamp=2000.0 + index, created=2000.0 + index)
            write_session_attachment(tmp_path / "sessions" / sid, team="lopdev", agent="", goal="")

        main_page = catalogue_page(tmp_path, limit=6)
        assert len(main_page.entries) == 6
        root = (tmp_path / "sessions").resolve()
        main_keys = {root / entry.id for entry in main_page.entries}
        assert main_keys.issubset(_ROW_CACHE.keys())

        scoped_page = catalogue_page(tmp_path, scope=CatalogueScope("team", "lopdev"), limit=2)
        assert len(scoped_page.entries) == 2
        # Main sidebar rows MUST remain cached after the scoped query!
        assert main_keys.issubset(_ROW_CACHE.keys())


class TestBirthDatesAreMemoizedNotBounded:
    """``load_catalog`` stamps every candidate's birth, but a warm call re-reads none.

    Reading ``created_at.json`` per candidate was 0.80 s of a 1.47 s desktop list
    at 9,400 directories (desktop load report D-F7). PR #1470's first cut read
    births only for rows that could reach the page, bounding each by its activity
    mtime, and review round 1 (F1/Q-1) showed that bound is unsound: a birth LATER
    than activity (hand-edited or restored sidecar, ``st_birthtime`` fallback)
    dropped the row from the page. So every candidate is stamped again, and the
    saving is a stat-validated in-process memo (``catalog._BIRTH_MEMO``). These pin
    the answer (identical to a full sort in BOTH directions, pins at their rank),
    the invalidation, the bound on the memo, and the warm-call cost.
    """

    @staticmethod
    def _counting_reads(run: Callable[[], Any]) -> tuple[Any, int]:
        """Count ``created_at.json`` opens during ``run`` (the read the memo saves)."""
        import builtins
        import io

        opened = [0]
        real_open = io.open

        def counting(file: Any, *args: Any, **kwargs: Any) -> Any:
            if str(file).endswith("created_at.json"):
                opened[0] += 1
            return real_open(file, *args, **kwargs)

        original = builtins.open, io.open
        builtins.open = io.open = counting  # type: ignore[assignment]
        try:
            return run(), opened[0]
        finally:
            builtins.open, io.open = original  # type: ignore[assignment]

    @staticmethod
    def _fresh_process() -> None:
        from local_operator.session import catalog

        catalog._BIRTH_MEMO.clear()

    def test_the_page_matches_a_full_sort_in_both_directions(self, tmp_path: Path) -> None:
        """Activity after birth (every writer's shape) AND before it (F1's shape).

        The second population is what a bounded selection got wrong: a row born
        newest but last active oldest must still lead the page.
        """
        import random

        self._fresh_process()
        rng = random.Random(1234)
        births: dict[str, float] = {}
        for index in range(120):
            session_id = f"user{index:08x}"
            born = 1_000.0 + rng.random() * 50_000.0
            births[session_id] = born
            # One in four drawn with activity BEFORE birth, by up to 60k s.
            skew = 60_000.0 * rng.random()
            stamp = born - skew if index % 4 == 0 else born + skew
            _session(tmp_path, session_id, created=born, stamp=max(stamp, 1.0))
        expected = sorted(births, key=lambda session_id: (-births[session_id], session_id))

        for limit in (1, 5, 25, 119, 200):
            entries = load_catalog(tmp_path, limit=limit)
            assert [entry.id for entry in entries] == expected[:limit], limit
            assert [entry.row.created_at for entry in entries] == [
                births[session_id] for session_id in expected[:limit]
            ]

    def test_a_newborn_row_with_the_oldest_activity_leads_a_full_page(self, tmp_path: Path) -> None:
        """QA round 1's Q-1 repro, verbatim in shape: the page is full before
        the violator's activity would ever be reached."""
        self._fresh_process()
        for index in range(12):
            _session(
                tmp_path,
                f"ordinary{index:04d}",
                created=1_000.0 + index,
                stamp=2_000.0 + index,
            )
        _session(tmp_path, "newborn_old_activity", created=999_999.0, stamp=1.0)

        entries = load_catalog(tmp_path, limit=5)

        assert [entry.id for entry in entries] == [
            "newborn_old_activity",
            "ordinary0011",
            "ordinary0010",
            "ordinary0009",
            "ordinary0008",
        ]

    def test_a_pinned_violator_comes_back_at_its_rank_not_appended(self, tmp_path: Path) -> None:
        """Review round 1's pinned shape: the pin ranks FIRST, so it is on the
        page, and is neither dropped nor appended after the page rows."""
        self._fresh_process()
        for index in range(30):
            _session(tmp_path, f"old{index:08x}", created=1_000.0 + index, stamp=1_000.0 + index)
        _session(tmp_path, "born_new_active_old", created=11_000.0, stamp=10.0)

        entries = load_catalog(tmp_path, limit=5, pinned_off_page=["born_new_active_old"])

        assert [entry.id for entry in entries] == [
            "born_new_active_old",
            "old0000001d",
            "old0000001c",
            "old0000001b",
            "old0000001a",
        ]

    def test_a_warm_call_reads_no_birth_and_a_cold_call_reads_each_once(
        self, tmp_path: Path
    ) -> None:
        """The cost the memo buys, stated as counts rather than time: a cold call
        reads each candidate's sidecar once (page hydration included), and an
        unchanged store is answered from the memo on every later call."""
        for index in range(300):
            _session(tmp_path, f"user{index:08x}", created=5_000.0 + index, stamp=6_000.0 + index)
        self._fresh_process()

        _cold, cold_reads = self._counting_reads(lambda: load_catalog(tmp_path, limit=20))
        warm, warm_reads = self._counting_reads(lambda: load_catalog(tmp_path, limit=20))

        assert cold_reads == 300, cold_reads
        assert warm_reads == 0, warm_reads
        assert [entry.id for entry in warm] == [f"user{i:08x}" for i in range(299, 279, -1)]

    def test_an_edited_sidecar_is_re_read(self, tmp_path: Path) -> None:
        """Invalidation on the sidecar's (inode, mtime_ns, size): an edit through
        a fresh file (new inode), an in-place rewrite of a different length, and
        the store writer's own hard-link publish all move the key."""
        self._fresh_process()
        for index in range(3):
            _session(tmp_path, f"user{index:08x}", created=1_000.0 + index, stamp=5_000.0)
        assert load_catalog(tmp_path)[0].id == "user00000002"

        target = tmp_path / "sessions" / "user00000000" / "created_at.json"
        replacement = target.with_name("created_at.json.new")
        replacement.write_text("9000.0", encoding="utf-8")
        os.replace(replacement, target)  # new inode
        assert load_catalog(tmp_path)[0].id == "user00000000"

        with open(target, "w", encoding="utf-8") as handle:  # same inode, new size
            handle.write("10.0")
        assert load_catalog(tmp_path)[-1].id == "user00000000"
        assert load_catalog(tmp_path)[-1].row.created_at == 10.0

    def test_a_sidecar_gained_or_lost_changes_the_answer(self, tmp_path: Path) -> None:
        """A directory with no readable sidecar is never memoized (its fallback
        birth has no key to validate), so both transitions are seen at once."""
        self._fresh_process()
        _session(tmp_path, "user00000001", created=2_000.0, stamp=5_000.0)
        _session(tmp_path, "user00000002", created=3_000.0, stamp=5_000.0)
        sidecar = tmp_path / "sessions" / "user00000001" / "created_at.json"
        load_catalog(tmp_path)

        sidecar.unlink()
        lost = {entry.id: entry.row.created_at for entry in load_catalog(tmp_path)}
        assert lost["user00000001"] != 2_000.0

        sidecar.write_text("4000.0", encoding="utf-8")
        gained = [entry.id for entry in load_catalog(tmp_path)]
        assert gained[0] == "user00000001"

    def test_a_renamed_or_recreated_directory_is_not_served_from_the_memo(
        self, tmp_path: Path
    ) -> None:
        self._fresh_process()
        _session(tmp_path, "user00000001", created=2_000.0, stamp=5_000.0)
        _session(tmp_path, "user00000002", created=3_000.0, stamp=5_000.0)
        load_catalog(tmp_path)

        # Renamed: a different id is a different memo key.
        (tmp_path / "sessions" / "user00000001").rename(tmp_path / "sessions" / "user00000009")
        renamed = {entry.id: entry.row.created_at for entry in load_catalog(tmp_path)}
        assert renamed == {"user00000009": 2_000.0, "user00000002": 3_000.0}

        # Recreated under the same id: the sidecar is a new inode.
        import shutil

        shutil.rmtree(tmp_path / "sessions" / "user00000002")
        _session(tmp_path, "user00000002", created=1_500.0, stamp=5_000.0)
        recreated = {entry.id: entry.row.created_at for entry in load_catalog(tmp_path)}
        assert recreated["user00000002"] == 1_500.0

    def test_the_memo_is_bounded_by_the_store_and_by_the_root_count(self, tmp_path: Path) -> None:
        from local_operator.session import catalog

        self._fresh_process()
        for index in range(10):
            _session(tmp_path, f"user{index:08x}", created=1_000.0 + index, stamp=5_000.0)
        load_catalog(tmp_path, limit=3)
        memo = catalog._BIRTH_MEMO[str(tmp_path / "sessions")]
        assert len(memo) == 10  # every candidate, not only the page

        import shutil

        for index in range(6):
            shutil.rmtree(tmp_path / "sessions" / f"user{index:08x}")
        load_catalog(tmp_path, limit=3)
        assert len(memo) == 4, "deleted sessions were not pruned"

        for store in range(catalog._BIRTH_MEMO_ROOTS + 2):
            other = tmp_path / f"store{store}"
            _session(other, "user00000001", created=1.0, stamp=2.0)
            load_catalog(other)
        assert len(catalog._BIRTH_MEMO) == catalog._BIRTH_MEMO_ROOTS

    @pytest.mark.parametrize("corrupt", ["null", '"1700000000"', "true", "{torn", ""])
    def test_an_unparseable_sidecar_is_answered_from_the_fallback_and_not_cached(
        self, tmp_path: Path, corrupt: str
    ) -> None:
        """Review round 2, F2: a sidecar that is PRESENT but does not parse gets
        its birth from ``origin.json`` (or ``st_birthtime``), which the memo key
        does not watch. Caching that answer served a stale fork birth after the
        origin changed; the answer must match an uncached read every time."""
        from local_operator.session.creation import session_created_at

        self._fresh_process()
        _session(tmp_path, "user00000001", created=5_000.0, stamp=10_000.0)
        directory = tmp_path / "sessions" / "user00000001"
        (directory / "created_at.json").write_text(corrupt, encoding="utf-8")
        origin = directory / "origin.json"
        origin.write_text(json.dumps({"origin": "fork", "forked_at": 2_000.0}), encoding="utf-8")

        assert load_catalog(tmp_path)[0].row.created_at == 2_000.0
        origin.write_text(json.dumps({"origin": "fork", "forked_at": 9_000.0}), encoding="utf-8")

        served = load_catalog(tmp_path)[0].row.created_at
        assert served == session_created_at(directory) == 9_000.0

    def test_a_corrupt_sidecar_repaired_in_place_is_seen_at_once(self, tmp_path: Path) -> None:
        """QA round 2: repair a corrupt sidecar to the SAME inode, size and
        nanosecond mtime. The corrupt read was never cached, so the repair is
        seen on the next call -- exactly as an uncached read sees it."""
        from local_operator.session.creation import session_created_at

        self._fresh_process()
        _session(tmp_path, "user00000001", created=5_000.0, stamp=10_000.0)
        sidecar = tmp_path / "sessions" / "user00000001" / "created_at.json"
        sidecar.write_text("nul", encoding="utf-8")  # same length as the repair below
        before = os.stat(sidecar)
        fallback = load_catalog(tmp_path)[0].row.created_at

        with open(sidecar, "r+", encoding="utf-8") as handle:
            handle.write("7.0")
        os.utime(sidecar, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = os.stat(sidecar)
        assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ), "fixture: the repair must be invisible to the memo key"

        repaired = load_catalog(tmp_path)[0].row.created_at
        assert fallback != 7.0
        assert repaired == session_created_at(sidecar.parent) == 7.0


def test_wakes_counts_scheduled_rows_only(tmp_path: Path) -> None:
    """A patience wait is invisible in the picker's wake count too.

    ``decorate_rows`` sets ``wakes`` from the raw index; that count drives the
    armed-wake glyph and the "Scheduled" status word, so a session whose only
    row is a hidden timer must read as having no wakes — and a real wake
    beside one still counts as one (design §8.2.2 item 5, the index-count
    consumers).
    """
    from local_operator.wakes import store as wake_store

    patience_row = {
        "id": "patience-1",
        "message": "",
        "next_due_at": 2,
        "kind": "patience",
        "hidden": True,
        "episode_id": "patience-1",
        "attempt": 1,
        "armed_at": 1,
    }
    _session(tmp_path, "aaaabbbbcccc", stamp=1000.0)
    wake_store.write_entry(
        tmp_path,
        "aaaabbbbcccc",
        cwd=str(tmp_path),
        schedules=[patience_row],
    )
    entry = next(e for e in load_catalog(tmp_path) if e.id == "aaaabbbbcccc")
    assert entry.row.wakes == 0

    wake_store.write_entry(
        tmp_path,
        "aaaabbbbcccc",
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "message": "m", "next_due_at": 3}, patience_row],
    )
    entry = next(e for e in load_catalog(tmp_path) if e.id == "aaaabbbbcccc")
    assert entry.row.wakes == 1
