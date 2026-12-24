"""GIL slice tuning for Local Operator's interactive processes.

WHY. Every Python thread in one process shares one GIL, and CPython's default
switch interval is 5 ms. A serve process under load has the event loop plus
several worker threads doing pure-Python row building, scanning and
serialization; each worker can hold the GIL for a full slice, so after a worker
wakes the loop can wait several slices before it can answer ``/health``,
admit a message or take an answer. Measured on 2026-12-24 with a 10 ms asyncio
timer and busy Python threads on the same interpreter:

    1 CPU thread:  p50 18.3 ms -> 6.0 ms   at 5 ms -> 1 ms interval
    4 CPU threads: p50 33.4 ms -> 26.0 ms  at 5 ms -> 1 ms interval
    16 CPU threads: p50 222.1 ms -> 97.0 ms, p95 654.7 ms -> 294.0 ms

with a ~5% wall cost for the same CPU-bound work over eight threads. That is
the trade this module makes: a serving process is a control plane first, so the
event loop must get turns within a millisecond even while readers are busy.
The same reasoning applies to a session runtime, which owns the event loop
that receives message admission and answer-gate frames while frontend state
and transcript work share its GIL.

WHAT IT DOES NOT CHANGE. Thread counts, work, freshness and ordering are all
untouched; every thread still runs to completion. It only changes how often a
thread is asked to give another thread a turn. An interval already shorter
than the target is left alone, and platforms/builds without a GIL simply keep
their current interval. Only the two interactive entry points call this; CLI
one-shots and tests keep the interpreter default.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

#: 1 ms rather than the 5 ms interpreter default: one slice is enough progress
#: for a worker's row build while bounding how long the loop can wait behind a
#: handful of them. 0.5 ms measured only ~8% lower p50 than 1 ms and doubled
#: the throughput cost, so 1 ms is the knee.
INTERACTIVE_SWITCH_INTERVAL_S = 0.001


def tune_interactive_switch_interval() -> float:
    """Use the shorter GIL slice in an interactive process; return the interval now in effect.

    Idempotent and safe to call at each process entry point. If the process
    already runs a shorter interval (an operator tuning, an embedding host) it
    is respected rather than widened back to 1 ms.
    """
    current = sys.getswitchinterval()
    if current > INTERACTIVE_SWITCH_INTERVAL_S:
        sys.setswitchinterval(INTERACTIVE_SWITCH_INTERVAL_S)
        logger.info(
            "GIL switch interval: %.3f ms -> %.3f ms for interactive responsiveness",
            current * 1000.0,
            INTERACTIVE_SWITCH_INTERVAL_S * 1000.0,
        )
    return sys.getswitchinterval()
