"""Bounded multi-pass ``gc.collect()`` for guards that assert an object is collectable.

WHY ONE ``gc.collect()`` IS NOT ENOUGH. A cyclic graph is freed by the collector, and
the collector runs Python code while it does so: ``__del__`` finalisers and weakref
callbacks execute DURING a pass. If that code drops the last external reference to
a second cyclic graph (an object that was still reachable when the pass marked
what is garbage), the second graph only becomes garbage after the mark and is
freed by the NEXT pass. CPython's own ``test.support.gc_collect()`` runs three
passes for exactly this reason, and CI captured the failure here: a disposed
``Session`` that survived the test's single collect (``collect() == 1284``) and was
freed by the very next one (``== 387``), with no thread, module or event-loop
holder and nothing left after loop turns. A guard that says "a disposed Session is
collectable" must not read a second pass as a leak.

WHAT THIS DOES NOT DO, ON PURPOSE. It never sleeps and never yields to the event
loop: an extra loop turn would let a pending callback release the object and change
what the guard proves (that the object is released by DISPOSAL, not by waiting). A
permanent holder -- a module global, a registry, a closure, a thread -- survives every
pass, so the guard keeps its power; the loop is bounded (``max_passes``) so it can
never turn "still alive" into a hang, and the caller's own assertion reports the
number of passes it took.

``max_passes`` defaults to 5: CPython's convention is 3, the one capture needed 2,
and the headroom is deliberately small -- a leak is not a thing more passes cure.
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

DEFAULT_MAX_PASSES = 5


def collect_until_released(ref: "weakref.ref[Any]", *, max_passes: int = DEFAULT_MAX_PASSES) -> int:
    """Run ``gc.collect()`` until ``ref`` is dead, at most ``max_passes`` times.

    Always runs at least one pass (the old single-collect pattern is the first
    iteration). Returns the number of passes used: ``< max_passes`` or a dead ``ref``
    means it was released; ``max_passes`` with a live ``ref`` means it was not, and the
    caller asserts that (``assert ref() is None, f"... after {passes} passes"``).
    """
    if max_passes < 1:
        raise ValueError(f"max_passes must be at least 1, got {max_passes}")
    for passes in range(1, max_passes + 1):
        gc.collect()
        if ref() is None:
            return passes
    return max_passes
