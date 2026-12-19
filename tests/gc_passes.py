"""Bounded multi-pass ``gc.collect()`` for guards that assert an object is collectable.

WHAT IS KNOWN. Two session-retention guards (``test_comms``,
``test_effective_access_republish``) assert that a disposed object is dead after ``del`` +
ONE ``gc.collect()``. In CI one of them (``test_comms``) had a survivor that died at the
SECOND pass (``collect()`` returned ``[1284, 387, 0]``), needed no event-loop turn, and no
holder was visible to ``gc.get_referrers`` (PR #5506 comment 7868166972; run 50492660688,
job 155798786884). ``test_effective_access_republish`` was never captured directly (its shard
was cancelled by fail-fast); it is treated as the same class because it has the same shape.

WHAT IS NOT ESTABLISHED: the mechanism. Two candidates fit, neither is proven:
  (a) a worker-thread reference, e.g. an executor work item holding a bound method of the
      Session until the worker loops. ``gc.get_referrers`` cannot see a reference held only
      in a running thread's frame local, so the probe could not have shown it.
  (b) garbage whose ``__del__``/weakref callback releases the last external reference
      DURING pass 1, so the survivor only becomes garbage for pass 2.
More passes cure both when the holder clears within a few passes (a thread gets time to
finish; a finaliser chain of depth d needs d + 1 passes, so ``max_passes=5`` covers depth 4).

WHAT THIS DOES NOT HIDE. It never sleeps and never yields to the event loop, so a holder
that only a loop turn releases is not cured, and a permanent holder (module global,
registry, closure, a thread that never ends) survives every pass: the guard keeps its
power, and the caller's assertion reports the passes used. The loop is bounded, so "still
alive" can never become a hang.

The unit tests in ``tests/unit/test_gc_passes.py`` prove this helper's behaviour on a
modelled cascade. They do not prove that it cures the CI failure; only CI can.
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

DEFAULT_MAX_PASSES = 5


def collect_until_released(ref: "weakref.ref[Any]", *, max_passes: int = DEFAULT_MAX_PASSES) -> int:
    """Run ``gc.collect()`` until ``ref`` is dead, at most ``max_passes`` times.

    Always runs at least one pass (the old single-collect pattern is the first
    iteration). Returns the number of passes used. It does not say whether ``ref``
    died: the caller asserts that (``assert ref() is None, f"... after {passes} passes"``).
    """
    if max_passes < 1:
        raise ValueError(f"max_passes must be at least 1, got {max_passes}")
    for passes in range(1, max_passes + 1):
        gc.collect()
        if ref() is None:
            return passes
    return max_passes
