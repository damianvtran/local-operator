"""Keep heavy-scope cells hermetic when the SUITE itself runs in a ``lop-heavy-*`` scope.

WHY. ``heavy_scope._probe`` treats a process whose own cgroup has a
``lop-heavy-*.scope`` component as NESTED: the outer scope already contains
the run, so it creates no scope and the release row says
``contained=outer-scope``. That is right for production, but node2 runs test
suites inside exactly such a scope (and slice 3 makes that the default), so
the cells that assert a FRESH scope's containment were reading the suite's own
wrapper rather than the code under test: two failed outright and every
``needs_scope`` cell skipped as ``nested-in-heavy-scope``.

HOW. Only the nested check is neutralised: :func:`strip_outer` drops the
``lop-heavy-*.scope`` components from what ``_own_cgroup`` reports, in this
process (:func:`neutralise`, :func:`fresh_probe`) and in the ``lop``
subprocesses the cells spawn (:func:`lop_argv` runs the real CLI through this
module's ``__main__``). Every other probe check (systemd-run on PATH, a live
user session, memory delegation, the trial scope) still runs for real, so a
host without scopes still skips or degrades with its real reason, and a fresh
scope is still started by the real ``systemd-run`` path. Nothing here changes
what a cell asserts; it makes the in-scope and out-of-scope runs see the same
host.
"""

from __future__ import annotations

import functools
import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from local_operator import heavy_scope

if TYPE_CHECKING:  # the ``lop`` child runs this module too: keep pytest out of it
    import pytest

#: The unpatched reader, captured at import so :func:`fresh_probe` never wraps a
#: cell's own monkeypatch.
_REAL_OWN_CGROUP: Callable[..., str] = heavy_scope._own_cgroup


def strip_outer(cgroup: str) -> str:
    """``cgroup`` without any ``lop-heavy-*.scope`` component (the outer scope)."""
    return "/".join(
        part
        for part in cgroup.split("/")
        if not (part.startswith(heavy_scope.UNIT_PREFIX) and part.endswith(".scope"))
    )


def _stripped(inner: Callable[..., str]) -> Callable[..., str]:
    def own_cgroup(path: Path = Path("/proc/self/cgroup")) -> str:
        return strip_outer(inner(path))

    return own_cgroup


def neutralise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide an outer heavy scope from this process's probe, for one cell.

    Wraps whatever ``_own_cgroup`` currently is (so a cell that simulates an
    outer scope first is neutralised on top of its simulation), and seeds the
    probe cache with the neutral answer so ``heavy_scope.run`` and the CLI's
    ``refuse_if_required`` agree with :func:`fresh_probe`. Both are undone at
    teardown; a cell may still patch ``probe`` itself.
    """
    monkeypatch.setattr(heavy_scope, "_own_cgroup", _stripped(heavy_scope._own_cgroup))
    monkeypatch.setattr(heavy_scope, "_PROBE_CACHE", [fresh_probe()])


@functools.cache
def fresh_probe() -> heavy_scope.Probe:
    """What ``heavy_scope.probe()`` answers on this host OUTSIDE any heavy scope.

    Computed once (the last check starts a real trial scope) and never stored in
    ``heavy_scope``'s own cache, so module import time cannot leak a nested
    answer into a cell.
    """
    current = heavy_scope._own_cgroup
    heavy_scope._own_cgroup = _stripped(_REAL_OWN_CGROUP)
    try:
        return heavy_scope._probe()
    finally:
        heavy_scope._own_cgroup = current


def lop_argv(*args: str, simulate_outer: str | None = None, hermetic: bool = True) -> list[str]:
    """``python … <args>`` that runs the real ``local_operator.cli`` with ``args``.

    ``hermetic`` (the default) neutralises an outer heavy scope in the child.
    ``simulate_outer`` makes the child believe its own cgroup is that path, so
    a regression cell can prove the nested path is live (``hermetic=False``)
    and that the neutraliser beats it (``hermetic=True``) on any host.
    """
    argv = [sys.executable, "-m", __name__]
    if simulate_outer is not None:
        argv += ["--simulate-outer", simulate_outer]
    if not hermetic:
        argv.append("--raw")
    return [*argv, "--", *args]


def _main(argv: list[str]) -> None:
    split = argv.index("--")
    own, rest = argv[:split], argv[split + 1 :]
    if "--simulate-outer" in own:
        simulated = own[own.index("--simulate-outer") + 1]
        heavy_scope._own_cgroup = lambda path=Path("/proc/self/cgroup"): simulated
    if "--raw" not in own:
        heavy_scope._own_cgroup = _stripped(heavy_scope._own_cgroup)
    # The CLI runs in THIS process (not a grandchild), so the pid a cell signals
    # and the lease's holder pid are still the ``lop`` process itself.
    sys.argv = [sys.argv[0], *rest]
    runpy.run_module("local_operator.cli", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    _main(sys.argv[1:])
