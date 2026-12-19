"""``tests.gc_passes.collect_until_released``: a bounded multi-pass collect for retention guards.

The two session-retention guards (``test_comms``/``test_effective_access_republish``)
assert that a disposed object is collectable after ``del`` + ``gc.collect()``. CI caught a
disposed ``Session`` that needed a SECOND pass: the first pass's finalisers released the last
external reference to a cyclic graph that the pass had already marked reachable. These tests
build that two-pass shape deterministically (RED against the old single-collect pattern), prove
the helper releases it, and keep the guard's power with a permanent-holder control.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import time
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from tests.gc_passes import DEFAULT_MAX_PASSES, collect_until_released


class _Target:
    """Weakly referenced, self-cyclic: only a collector pass can free it."""

    def __init__(self) -> None:
        self.me = self


class _Holder:
    """A live object that is the target's only external reference."""

    target: _Target | None = None


class _Trigger:
    """Cyclic garbage whose FINALISER, run inside a pass, releases the holder's reference.

    The target was reachable (via the holder) when that pass marked what is garbage, so the
    pass cannot free it; only after the finaliser has run does it become garbage, and the next
    pass frees it. This is the cascade shape CI captured: pass 1 left the object, pass 2 freed it.
    """

    def __init__(self, holder: _Holder) -> None:
        self.holder = holder
        self.me = self  # a cycle, so refcounting cannot finalise it before the collector runs

    def __del__(self) -> None:
        self.holder.target = None


@pytest.fixture
def gc_by_hand() -> Iterator[None]:
    """Automatic collection off, so only the test's explicit passes run; restored after."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _make_cascade() -> tuple[_Holder, weakref.ref[_Target]]:
    holder = _Holder()
    target = _Target()
    ref = weakref.ref(target)
    holder.target = target
    del target
    _Trigger(holder)  # unreachable on return; a pass must finalise it
    return holder, ref


def _make_permanent_holder() -> tuple[list[_Target], weakref.ref[_Target]]:
    # A strong reference that survives every pass: what a real leak (a registry, a module global,
    # a thread's frame) looks like to the collector.
    target = _Target()
    return [target], weakref.ref(target)


def test_a_single_collect_leaves_the_cascade_alive_the_old_pattern(gc_by_hand: None) -> None:
    """RED against the old shape: ``del`` + ONE ``gc.collect()`` + ``assert ref() is None``."""
    holder, ref = _make_cascade()
    gc.collect()
    assert ref() is not None  # the old assertion would fail here
    gc.collect()
    assert ref() is None  # ...and it was never leaked: the next pass frees it
    assert holder.target is None


def test_the_helper_releases_the_cascade_in_two_passes(gc_by_hand: None) -> None:
    """GREEN: the same shape, through the helper."""
    holder, ref = _make_cascade()
    passes = collect_until_released(ref)
    assert ref() is None
    assert passes == 2
    assert holder.target is None


def test_an_already_collectable_object_costs_exactly_one_pass(
    gc_by_hand: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The common case is unchanged: one ``gc.collect()``, exactly as the old pattern."""
    calls = _count_collects(monkeypatch)
    ref = weakref.ref(_Target())  # unreferenced immediately; the cycle needs a pass
    assert collect_until_released(ref) == 1
    assert ref() is None
    assert calls() == 1


def test_a_permanent_holder_is_not_released_and_the_guard_still_fails(
    gc_by_hand: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CONTROL: extra passes must not turn a real leak green."""
    calls = _count_collects(monkeypatch)
    holder, ref = _make_permanent_holder()
    passes = collect_until_released(ref)
    assert passes == DEFAULT_MAX_PASSES
    assert ref() is not None, "a permanent holder must survive every pass"
    assert (
        calls() == DEFAULT_MAX_PASSES
    ), "the loop is bounded: it makes at most max_passes collects"
    # The guard as the two real tests write it: the assertion fails, and says how many passes ran.
    with pytest.raises(AssertionError, match=rf"after {passes} gc\.collect\(\) passes"):
        assert ref() is None, f"still alive after {passes} gc.collect() passes"
    assert holder  # keep the strong reference live to here


@pytest.mark.parametrize("max_passes", [1, 2, 3, 7])
def test_the_bound_is_max_passes_exactly(
    gc_by_hand: None, monkeypatch: pytest.MonkeyPatch, max_passes: int
) -> None:
    calls = _count_collects(monkeypatch)
    holder, ref = _make_permanent_holder()
    assert collect_until_released(ref, max_passes=max_passes) == max_passes
    assert calls() == max_passes
    assert ref() is not None and holder


def test_one_pass_is_not_enough_when_the_bound_is_one(gc_by_hand: None) -> None:
    """``max_passes=1`` is the old pattern: the cascade is still alive, and says so."""
    holder, ref = _make_cascade()
    assert collect_until_released(ref, max_passes=1) == 1
    assert ref() is not None
    assert holder.target is None  # released by the finaliser, freed only by the next pass


def test_the_bound_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        collect_until_released(weakref.ref(_Target()), max_passes=0)


def test_it_never_sleeps_and_never_yields_to_the_loop(
    gc_by_hand: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop turn or a sleep would change what the guard proves; the helper is plain sync code."""
    assert not inspect.iscoroutinefunction(collect_until_released)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the helper must not sleep or yield")

    monkeypatch.setattr(time, "sleep", forbidden)
    monkeypatch.setattr(asyncio, "sleep", forbidden)
    holder, ref = _make_cascade()
    assert collect_until_released(ref) == 2
    assert holder.target is None


def _count_collects(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    real_collect = gc.collect
    count = [0]

    def counting(*args: Any, **kwargs: Any) -> int:
        count[0] += 1
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", counting)
    return lambda: count[0]
