"""Unit tests for ``local_operator.stat_cache`` (StatFileCache & StatDirCache)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.stat_cache import StatDirCache, StatFileCache, clone_json

REPO = Path(__file__).resolve().parent.parent.parent


def test_stat_cache_module_is_strictly_stdlib_only() -> None:
    """Fresh-interpreter guard: ``local_operator.stat_cache`` must import stdlib only."""
    probe = (
        "import importlib, json, sys; "
        "importlib.import_module('local_operator.stat_cache'); "
        "print(json.dumps(sorted(sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    modules = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    ours = sorted(m for m in modules if m == "local_operator" or m.startswith("local_operator."))
    assert ours == ["local_operator", "local_operator.stat_cache"], ours
    for forbidden in ("asyncio", "pydantic", "httpx", "requests", "textual", "yaml", "tiktoken"):
        assert forbidden not in modules, f"unexpected import {forbidden}"


def test_stat_file_cache_hit_miss_atomic_replace_and_inplace_edit(tmp_path: Path) -> None:
    cache: StatFileCache[dict[str, Any]] = StatFileCache(maxsize=16)
    target = tmp_path / "item.json"
    target.write_text(json.dumps({"v": 1}), encoding="utf-8")

    loads = 0

    def loader(path: Path) -> dict[str, Any]:
        nonlocal loads
        loads += 1
        return json.loads(path.read_text(encoding="utf-8"))

    assert cache.get_or_load(target, loader) == {"v": 1}
    assert loads == 1

    # Unchanged file -> cache hit, 0 loader calls.
    assert cache.get_or_load(target, loader) == {"v": 1}
    assert loads == 1

    # Atomic replace (new inode) invalidates immediately.
    staged = tmp_path / "item.json.tmp"
    staged.write_text(json.dumps({"v": 2}), encoding="utf-8")
    os.replace(staged, target)
    assert cache.get_or_load(target, loader) == {"v": 2}
    assert loads == 2

    # In-place edit (same inode, new size/mtime) invalidates immediately.
    ino_before = target.stat().st_ino
    with target.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"v": 300, "extra": "changed-in-place"}))
    assert target.stat().st_ino == ino_before
    assert cache.get_or_load(target, loader) == {"v": 300, "extra": "changed-in-place"}
    assert loads == 3


def test_stat_file_cache_never_caches_missing_or_corrupt_files(tmp_path: Path) -> None:
    cache: StatFileCache[dict[str, Any]] = StatFileCache(maxsize=16)
    target = tmp_path / "absent.json"
    loads = 0

    def tolerant_loader(path: Path) -> dict[str, Any] | None:
        nonlocal loads
        loads += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    # Absent file -> None, loader not even called, nothing cached.
    assert cache.get_or_load(target, tolerant_loader) is None
    assert loads == 0
    assert len(cache) == 0

    # Creating the file later is observed immediately.
    target.write_text("{corrupt", encoding="utf-8")
    assert cache.get_or_load(target, tolerant_loader) is None
    assert loads == 1
    assert len(cache) == 0

    # Corrupt file is NOT cached, so calling again still retries loader.
    assert cache.get_or_load(target, tolerant_loader) is None
    assert loads == 2
    assert len(cache) == 0

    # Repairing the file loads and caches cleanly.
    target.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert cache.get_or_load(target, tolerant_loader) == {"ok": True}
    assert loads == 3
    assert len(cache) == 1

    # Deleting the file evicts the stale entry immediately.
    target.unlink()
    assert cache.get_or_load(target, tolerant_loader) is None
    assert len(cache) == 0

    # Loader exception propagates and caches nothing.
    target.write_text("boom", encoding="utf-8")

    def failing_loader(_path: Path) -> dict[str, Any]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        cache.get_or_load(target, failing_loader)
    assert len(cache) == 0


def test_stat_file_cache_extra_key_lru_eviction_and_invalidate(tmp_path: Path) -> None:
    cache: StatFileCache[str] = StatFileCache(maxsize=3)
    files = [tmp_path / f"f{i}.txt" for i in range(4)]
    for i, path in enumerate(files):
        path.write_text(f"body-{i}", encoding="utf-8")

    calls: list[tuple[str, Any]] = []

    def make_loader(tag: Any):
        def _load(path: Path) -> str:
            calls.append((path.name, tag))
            return f"{path.read_text(encoding='utf-8')}:{tag}"

        return _load

    # Same path with two distinct extra_keys caches independently.
    assert cache.get_or_load(files[0], make_loader(10), extra_key=10) == "body-0:10"
    assert cache.get_or_load(files[0], make_loader(20), extra_key=20) == "body-0:20"
    assert cache.get_or_load(files[1], make_loader(10), extra_key=10) == "body-1:10"
    assert len(cache) == 3

    # Touch (f0, 10) to promote it, then add f2 -> (f0, 20) is LRU and evicted.
    assert cache.get_or_load(files[0], make_loader(10), extra_key=10) == "body-0:10"
    assert cache.get_or_load(files[2], make_loader(10), extra_key=10) == "body-2:10"
    assert len(cache) == 3

    before = len(calls)
    assert cache.get_or_load(files[0], make_loader(10), extra_key=10) == "body-0:10"
    assert len(calls) == before, "promoted entry must remain cached"
    assert cache.get_or_load(files[0], make_loader(20), extra_key=20) == "body-0:20"
    assert len(calls) == before + 1, "evicted LRU entry must reload"

    # Targeted invalidate drops only one extra_key; bare invalidate drops all for path.
    cache.invalidate(files[0], extra_key=10)
    assert cache.get_or_load(files[0], make_loader(20), extra_key=20) == "body-0:20"
    assert len(calls) == before + 1
    cache.invalidate(files[0])
    assert cache.get_or_load(files[0], make_loader(20), extra_key=20) == "body-0:20"
    assert len(calls) == before + 2


def test_stat_file_cache_defensive_copy_isolates_cold_and_warm_mutations(tmp_path: Path) -> None:
    cache: StatFileCache[dict[str, Any]] = StatFileCache(maxsize=8)
    target = tmp_path / "doc.json"
    target.write_text(json.dumps({"items": [{"n": 1}]}), encoding="utf-8")

    loader = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731

    # Mutate the cold (miss) return value.
    first = cache.get_or_load(target, loader, copy_fn=clone_json)
    assert first == {"items": [{"n": 1}]}
    assert first is not None
    first["items"].append({"n": 999})
    first["items"][0]["n"] = -1

    # Warm hit must be completely unaffected.
    second = cache.get_or_load(target, loader, copy_fn=clone_json)
    assert second == {"items": [{"n": 1}]}
    assert second is not None
    second["items"].clear()

    # Third hit must still be pristine.
    assert cache.get_or_load(target, loader, copy_fn=clone_json) == {"items": [{"n": 1}]}


def test_stat_file_cache_stat_before_read_race_resolves_toward_reread(tmp_path: Path) -> None:
    """If an external writer replaces the file mid-read, the next call misses and re-reads."""
    cache: StatFileCache[str] = StatFileCache(maxsize=8)
    target = tmp_path / "race.txt"
    target.write_text("v1", encoding="utf-8")

    calls = 0

    def racing_loader(path: Path) -> str:
        nonlocal calls
        calls += 1
        old_val = path.read_text(encoding="utf-8")
        if calls == 1:
            # Simulate an external writer replacing the file after stat() ran.
            staged = tmp_path / "race.txt.new"
            staged.write_text("v2-longer", encoding="utf-8")
            os.replace(staged, path)
        return old_val

    assert cache.get_or_load(target, racing_loader) == "v1"
    # Stored under v1's pre-read stat sig, so the next call sees v2's stat sig and reloads!
    assert cache.get_or_load(target, racing_loader) == "v2-longer"
    assert calls == 2


def test_stat_file_cache_thread_safety_under_concurrent_access(tmp_path: Path) -> None:
    cache: StatFileCache[dict[str, int]] = StatFileCache(maxsize=8)
    paths = [tmp_path / f"t{i}.json" for i in range(16)]
    for i, path in enumerate(paths):
        path.write_text(json.dumps({"i": i}), encoding="utf-8")

    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for step in range(40):
                p = paths[(tid + step) % len(paths)]
                val = cache.get_or_load(
                    p,
                    lambda path: json.loads(path.read_text(encoding="utf-8")),
                    copy_fn=clone_json,
                )
                assert val is not None and "i" in val
                if step % 13 == 0:
                    cache.invalidate(p)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert len(cache) <= 8


def test_stat_dir_cache_scans_without_creating_and_invalidates_inplace(tmp_path: Path) -> None:
    cache: StatDirCache[dict[str, Any]] = StatDirCache(maxsize=64)
    missing = tmp_path / "does-not-exist"
    assert cache.scan_entries(missing, lambda p: json.loads(p.read_text())) == []
    assert not missing.exists(), "absent dir scan must create nothing"

    # Non-FileNotFoundError OSError propagates when raise_on_error=True.
    not_a_dir = tmp_path / "file-not-dir"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        cache.scan_entries(not_a_dir, lambda p: json.loads(p.read_text()), raise_on_error=True)

    store = tmp_path / "store"
    store.mkdir()
    (store / "a.json").write_text(json.dumps({"id": "a", "rows": [1]}), encoding="utf-8")
    (store / "b.json").write_text(json.dumps({"id": "b", "rows": [2]}), encoding="utf-8")
    (store / ".tmp.json").write_text(json.dumps({"id": "dot"}), encoding="utf-8")
    (store / "notes.txt").write_text("ignore", encoding="utf-8")

    parsed: list[str] = []

    def loader(path: Path) -> dict[str, Any]:
        parsed.append(path.name)
        return json.loads(path.read_text(encoding="utf-8"))

    first = dict(cache.scan_entries(store, loader))
    assert parsed == ["a.json", "b.json"]
    assert list(first) == ["a.json", "b.json"]

    # Mutate returned value -> must not poison cache.
    first["a.json"]["rows"].append(999)

    # Second scan parses ZERO unchanged files and returns pristine copies.
    parsed.clear()
    second = dict(cache.scan_entries(store, loader))
    assert parsed == []
    assert second["a.json"]["rows"] == [1]

    # In-place edit (same inode) of b.json re-parses ONLY b.json.
    b_path = store / "b.json"
    ino = b_path.stat().st_ino
    with b_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "b", "rows": [2, 3, 4]}))
    assert b_path.stat().st_ino == ino

    parsed.clear()
    third = dict(cache.scan_entries(store, loader))
    assert parsed == ["b.json"]
    assert third["b.json"]["rows"] == [2, 3, 4]


def test_a_warm_hit_never_takes_the_cache_lock(tmp_path: Path) -> None:
    """Hits read an immutable snapshot: no lock, so readers never convoy.

    The live incident was many worker threads blocked on this one lock inside
    warm ``get_or_load`` calls. Wrap the lock in a counter and prove a hit --
    with a ``copy_fn``, the costliest kind -- does not touch it; a mutation
    still does.
    """
    cache: StatFileCache[dict[str, int]] = StatFileCache(maxsize=8)
    target = tmp_path / "hot.json"
    target.write_text(json.dumps({"i": 1}), encoding="utf-8")

    def load(path: Path) -> dict[str, int]:
        return json.loads(path.read_text(encoding="utf-8"))

    assert cache.get_or_load(target, load, copy_fn=clone_json) == {"i": 1}

    class CountingLock:
        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.entries = 0

        def __enter__(self) -> Any:
            self.entries += 1
            return self.inner.__enter__()

        def __exit__(self, *exc: Any) -> Any:
            return self.inner.__exit__(*exc)

    proxy = CountingLock(cache._lock)
    # The lock attribute is typed as the concrete lock class; the proxy is a
    # duck-typed stand-in for it, hence the cast.
    cache._lock = cast(Any, proxy)
    try:
        for _ in range(5):
            hit = cache.get_or_load(target, load, copy_fn=clone_json)
            assert hit == {"i": 1}
        assert proxy.entries == 0, "a warm hit must not acquire the cache lock"
        cache.invalidate(target)
        assert proxy.entries == 1, "invalidate still republishes under the lock"
    finally:
        cache._lock = proxy.inner
    assert len(cache) == 0


def test_a_warm_copy_never_holds_the_cache_lock(tmp_path: Path) -> None:
    """One caller's slow copy must not stall another thread's warm hit.

    The copy waits for a second reader to finish. With the copy inside the lock
    that reader could never get in, so the wait below would time out.
    """
    cache: StatFileCache[dict[str, int]] = StatFileCache(maxsize=8)
    slow, other = tmp_path / "slow.json", tmp_path / "other.json"
    for path in (slow, other):
        path.write_text(json.dumps({"i": 1}), encoding="utf-8")

    def load(path: Path) -> dict[str, int]:
        return json.loads(path.read_text(encoding="utf-8"))

    for path in (slow, other):
        cache.get_or_load(path, load)

    other_read = threading.Event()

    def read_other() -> None:
        cache.get_or_load(other, load)
        other_read.set()

    finished: list[bool] = []

    def slow_copy(value: dict[str, int]) -> dict[str, int]:
        threading.Thread(target=read_other, daemon=True).start()
        finished.append(other_read.wait(10))
        return dict(value)

    first = cache.get_or_load(slow, load, copy_fn=slow_copy)
    assert finished == [True]
    assert first is not None and first == {"i": 1}
    first["i"] = 99
    assert cache.get_or_load(slow, load, copy_fn=clone_json) == {"i": 1}
