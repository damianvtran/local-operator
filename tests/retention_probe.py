"""THROWAWAY CI diagnostic -- do not merge. Probe for the 3.13 session-retention flake.

WHY THIS EXISTS. Since #5492 landed, two tests that assert "a disposed object is
collectable" fail on Python 3.13 in about half the CI runs that include them and
never on 3.12, and they could not be reproduced on a developer machine (60
in-process repeats, whole files, the pair, with coverage: all green). The tests
only say THAT an object survived ``del`` + one ``gc.collect()``; this module says
WHAT holds it and WHICH of three explanations is true:

* H1 -- a manual ``gc.collect()`` returned without collecting because another
  thread was already inside a GC pass (CPython returns 0 immediately while
  ``collecting`` is set, and a finaliser such as ``Transcript.__del__`` can let
  that thread be preempted mid-pass). One collect then proves nothing.
* H2 -- a pending event-loop callback / task wake-up holds the object for one or
  two loop turns (a timing artifact the next turn releases).
* H3 -- #5492's new ``local_operator.computer_use*`` modules change something at
  import time.

CONTRACT. :func:`assert_collected` is a drop-in for ``assert ref() is None``: when
the object is already dead it returns silently (no output, no extra loop turn);
when it survived it prints a diagnostic and then ALWAYS raises ``AssertionError``.
It never masks the failure and never retries until green.

WHAT IT PRINTS (stderr, plus a JSON copy under ``test-artifacts/process-proof/``
that the shard's ``if: always()`` upload keeps even if fail-fast cancels the job
before pytest's own failure section is rendered): collect() return values, gc
state, bounded referrer chains to a root, every thread's innermost frames, the
loop's pending callbacks, the verdict after three loop turns, interpreter and
coverage facts. It never prints environment variables, file contents, locals or
arbitrary ``repr()`` -- only type names, qualified names, ``file:line`` and
short identifier-like dict keys.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import json
import os
import sys
import threading
import types
import weakref
from collections import deque
from pathlib import Path
from typing import Any

_CLIP = 200
_MAX_DEPTH = 8
_MAX_BRANCH = 6
_MAX_CHAINS = 40
_PREFIX_HOPS = 5
_MAX_NODES = 400
_FRAMES_PER_THREAD = 6
_MAX_ARTIFACT_BYTES = 90_000  # the process-proof lane's per-file contract is 96 KiB
_THIS_FILE = __file__


def _clip(text: str, limit: int = _CLIP) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _qualname(obj: Any) -> str:
    name = getattr(obj, "__qualname__", None)
    if isinstance(name, str):
        return name
    inner = getattr(obj, "func", None)  # functools.partial
    if inner is not None:
        return f"partial({_qualname(inner)})"
    return type(obj).__qualname__


def _short_keys(mapping: dict[Any, Any]) -> str:
    # Key NAMES of an object/module namespace identify the holder; arbitrary dicts
    # may be keyed by tokens, so only short identifier-like str keys are shown.
    if mapping is getattr(os.environ, "_data", None):
        return "dict<os.environ omitted>"
    shown: list[str] = []
    for key in list(mapping)[:6]:
        shown.append(
            key
            if isinstance(key, str) and key.isidentifier() and len(key) <= 24
            else f"<{type(key).__name__}>"
        )
    return f"dict[len={len(mapping)}:{','.join(shown)}]"


def _describe(obj: Any) -> str:
    """One bounded, side-effect-free line naming ``obj``; never ``repr()``s it."""
    cls = type(obj)
    try:
        if isinstance(obj, types.ModuleType):
            return _clip(f"module:{obj.__name__}")
        if isinstance(obj, types.FrameType):
            code = obj.f_code
            return _clip(
                f"frame:{code.co_qualname}@{os.path.basename(code.co_filename)}:{obj.f_lineno}"
            )
        if isinstance(obj, (types.CoroutineType, types.GeneratorType, types.AsyncGeneratorType)):
            return _clip(f"{cls.__name__}:{_qualname(obj)}")
        if isinstance(obj, types.MethodType):
            return _clip(f"method:{_qualname(obj.__func__)} of {type(obj.__self__).__qualname__}")
        if isinstance(obj, types.FunctionType):
            return _clip(f"function:{obj.__module__}.{obj.__qualname__}")
        if isinstance(obj, types.CellType):
            return "cell"
        if isinstance(obj, functools.partial):
            return _clip(f"partial:{_qualname(obj.func)}")
        if isinstance(obj, asyncio.Task):
            return _clip(f"Task:{_qualname(obj.get_coro())}:{obj._state}")
        if isinstance(obj, asyncio.Future):
            return _clip(f"Future:{obj._state}")
        if isinstance(obj, asyncio.Handle):
            return _clip(f"Handle:{_qualname(obj._callback)}")
        if isinstance(obj, threading.Thread):
            return _clip(f"Thread:{obj.name}")
        if isinstance(obj, dict):
            return _clip(_short_keys(obj))
        if isinstance(obj, (list, tuple, set, frozenset, deque)):
            return f"{cls.__name__}[{len(obj)}]"
        return _clip(f"{cls.__module__}.{cls.__qualname__}@{id(obj):x}")
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must never raise
        return f"<describe failed: {type(exc).__name__}>"


def _is_root(node: Any) -> bool:
    """A holder the walk stops at: past a module namespace every function in the module
    refers back to it through ``__globals__``, which fans the walk out into noise."""
    if isinstance(node, (types.ModuleType, type)):
        return True
    return (
        isinstance(node, dict) and "__name__" in node and ("__spec__" in node or "__file__" in node)
    )


def _referrer_chains(target: Any) -> list[str]:
    """Bounded referrer chains from ``target`` up to a root (module / dead end).

    Returns STRINGS only: every container built here is released on return so the
    caller's later ``gc.collect()`` experiments are not perturbed by this walk.
    """
    chains: list[str] = []
    seen: set[int] = {id(target)}
    own: set[int] = set()
    budget = [_MAX_NODES]

    def foreign(ref: Any) -> bool:
        if id(ref) in own:
            return False
        # This module's own frames hold ``node``/``refs`` locals: noise, not holders.
        return not (
            isinstance(ref, types.FrameType)
            and ref.f_code.co_filename.endswith("retention_probe.py")
        )

    def walk(node: Any, path: list[str], depth: int) -> None:
        if len(chains) >= _MAX_CHAINS or budget[0] <= 0:
            return
        budget[0] -= 1
        refs = [r for r in gc.get_referrers(node) if foreign(r) and id(r) not in seen]
        if depth >= _MAX_DEPTH or not refs or _is_root(node):
            chains.append(" <- ".join(path))
            return
        own.add(id(refs))
        try:
            # Index, not ``refs[:N]``: a slice is a fresh list holding every node in it, so
            # the walk would report ITS OWN temporary as a holder of each parent.
            for index in range(min(len(refs), _MAX_BRANCH)):
                ref = refs[index]
                seen.add(id(ref))
                walk(ref, path + [_describe(ref)], depth + 1)
        finally:
            own.discard(id(refs))
            del refs

    walk(target, [_describe(target)], 0)
    # Chains that differ only far from the survivor (a hub such as the event loop or a
    # module has dozens of referrers) are one finding: keep the first per nearest-holder
    # prefix and say how many were folded, so the budget shows DISTINCT holders.
    kept: dict[str, tuple[str, int]] = {}
    for chain in chains:
        key = " <- ".join(chain.split(" <- ")[:_PREFIX_HOPS])
        first, count = kept.get(key, (chain, 0))
        kept[key] = (first, count + 1)
    return [
        f"{first}  [+{count - 1} chains sharing this nearest holder]" if count > 1 else first
        for first, count in kept.values()
    ]


def _thread_stacks() -> list[str]:
    lines: list[str] = []
    frames = sys._current_frames()
    known = {t.ident for t in threading.enumerate()}
    lines.append(
        f"threading.enumerate: {len(known)} thread(s); active_count={threading.active_count()}"
    )
    for thread in threading.enumerate():
        frame = frames.get(thread.ident) if thread.ident is not None else None
        stack: list[str] = []
        while frame is not None and len(stack) < _FRAMES_PER_THREAD:
            code = frame.f_code
            stack.append(
                f"{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_qualname}"
            )
            frame = frame.f_back
        lines.append(
            _clip(
                f"  [{thread.name}] daemon={thread.daemon} alive={thread.is_alive()} :: "
                + " < ".join(stack),
                600,
            )
        )
    for ident, frame in frames.items():
        if ident not in known:
            code = frame.f_code
            lines.append(
                f"  [foreign thread {ident}] "
                f"{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_qualname}"
            )
    del frames
    return lines


def _loop_state() -> list[str]:
    loop = asyncio.get_running_loop()
    ready = list(getattr(loop, "_ready", ()))
    lines = [f"loop._ready: {len(ready)} pending handle(s)"]
    for handle in ready[:25]:
        lines.append(_clip(f"  - {_qualname(getattr(handle, '_callback', None))}"))
    scheduled = list(getattr(loop, "_scheduled", ()))
    lines.append(f"loop._scheduled: {len(scheduled)} timer(s)")
    for timer in scheduled[:10]:
        lines.append(
            _clip(
                f"  - +{timer.when() - loop.time():.3f}s "
                f"{_qualname(getattr(timer, '_callback', None))} cancelled={timer.cancelled()}"
            )
        )
    del ready, scheduled
    return lines


def _gc_facts() -> list[str]:
    return [
        f"gc.isenabled={gc.isenabled()} threshold={gc.get_threshold()} count={gc.get_count()} "
        f"freeze_count={gc.get_freeze_count()} debug={gc.get_debug()} "
        f"garbage={len(gc.garbage)} callbacks={len(gc.callbacks)}",
        f"gc.get_stats={gc.get_stats()}",
    ]


def _live_counts() -> str:
    counts: dict[str, list[int]] = {}
    for obj in gc.get_objects():
        name = type(obj).__name__
        if name in {"Session", "ServingSessionHandle", "Transcript", "AsyncJobManager"}:
            row = counts.setdefault(name, [0, 0])
            row[0] += 1
            row[1] += bool(getattr(obj, "_disposed", False) or getattr(obj, "_disposing", False))
    return "live objects (total, disposed): " + ", ".join(
        f"{k}={v[0]}/{v[1]}" for k, v in sorted(counts.items())
    )


def _environment_facts() -> list[str]:
    tools: dict[int, str] = {}
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        for tool_id in range(6):
            name = monitoring.get_tool(tool_id)
            if name:
                tools[tool_id] = name
    sysmon_coverage = "coverage" in sys.modules and any("overage" in n for n in tools.values())
    modules = sorted(
        m
        for m in sys.modules
        if m.startswith("local_operator.computer_use")
        or m == "local_operator.providers.model_tiers"
    )
    return [
        f"python {sys.version.replace(chr(10), ' ')} platform={sys.platform} "
        f"switchinterval={sys.getswitchinterval()}",
        f"xdist_worker={os.environ.get('PYTEST_XDIST_WORKER')} pid={os.getpid()}",
        f"sys.monitoring tools in use={tools or 'none'} "
        f"(coverage sysmon core active: {sysmon_coverage})",
        f"sys.gettrace={'set' if sys.gettrace() else 'none'} "
        f"sys.getprofile={'set' if sys.getprofile() else 'none'} "
        f"coverage imported={'coverage' in sys.modules}",
        f"H3 computer_use / model_tiers modules in sys.modules ({len(modules)}): {modules}",
        _live_counts(),
    ]


def _write_artifact(label: str, iteration: int, text: str) -> None:
    # Only on CI: a local run must not drop files into the checkout. ``test-artifacts/``
    # is git-ignored and the shard's `if: always()` junit-timings upload keeps
    # ``process-proof/*.json`` even when fail-fast cancels the job before pytest
    # renders its failure section.
    if not os.environ.get("CI"):
        return
    try:
        target = Path(_THIS_FILE).resolve().parents[1] / "test-artifacts" / "process-proof"
        target.mkdir(parents=True, exist_ok=True)
        body = json.dumps(
            {"label": label, "iteration": iteration, "pid": os.getpid(), "text": text}
        )
        if len(body) > _MAX_ARTIFACT_BYTES:
            body = json.dumps(
                {
                    "label": label,
                    "iteration": iteration,
                    "pid": os.getpid(),
                    "text": text[:60_000] + "\n...truncated",
                }
            )
        (target / f"retention-diag-{label}-{iteration}-{os.getpid()}.json").write_text(
            body, encoding="utf-8"
        )
    except (
        Exception
    ):  # noqa: BLE001 -- the artifact is best effort; the failure below is the signal
        pass


async def assert_collected(
    ref: "weakref.ref[Any]", *, label: str, iteration: int, first_collect: int
) -> None:
    """Replace ``assert ref() is None`` after the test's own single ``gc.collect()``.

    ``first_collect`` is that collect's return value. Survivor => diagnose, then raise.
    """
    if ref() is None:
        return

    # 1. SNAPSHOT first, while the survivor is exactly as the original assertion saw
    #    it: the later collects/loop turns can free it and erase the evidence.
    facts = _environment_facts() + _gc_facts()
    # Threads BEFORE the referrer walk: ``sys._current_frames()`` materialises each
    # thread's interpreter frames as frame objects, and a local held only by a running
    # frame is invisible to ``gc.get_referrers`` until it is.
    threads = _thread_stacks()
    chains = _referrer_chains(ref())
    loop = _loop_state()

    # 2. H1: two MORE manual collects (the test's own was the first).
    verdict = "never"
    returns = [first_collect]
    for index in (2, 3):
        returns.append(gc.collect())
        if ref() is None and verdict == "never":
            verdict = f"collect#{index}"

    # 3. H2: three loop turns, a collect after each.
    turns: list[int] = []
    for turn in (1, 2, 3):
        await asyncio.sleep(0)
        turns.append(gc.collect())
        if ref() is None and verdict == "never":
            verdict = f"loop-turn#{turn}"

    summary = (
        f"RETENTION-DIAG {label} iteration={iteration}: survivor after the test's single "
        f"gc.collect(); "
        f"collect returns (1st=test's own, 2nd, 3rd)={returns}; died after: {verdict}; "
        f"collect returns after loop turns 1-3={turns}"
    )
    report = [
        summary,
        "-- (f) environment --",
        *facts,
        "-- (b) referrer chains (survivor <- holder <- ... <- root) --",
    ]
    report += [f"  {i}: {chain}" for i, chain in enumerate(chains)] or [
        "  (no foreign referrers: the object was only held by this probe's own frames)"
    ]
    report += ["-- (c) threads --", *threads, "-- (d) event loop --", *loop]
    text = "\n".join(report)
    print(text, file=sys.stderr, flush=True)
    _write_artifact(label, iteration, text)
    raise AssertionError(summary)
