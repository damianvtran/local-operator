"""The desktop's read plane answers on a fresh install without creating one.

MEASURED, on an isolated config root, before the fix this file pins: ``GET
/v1/desktop/commands`` returned 200 and left ``<config>/network`` and
``<config>/network/networks`` on disk, so ``utils.desktop_mesh.has_any_network`` —
an ``is_dir`` probe and honest on its own — answered that this device was in a
mesh it had never joined. A renderer reading that answer draws a mesh surface;
the machine has no relay, no identity and no record.

``tests/unit/network/test_reads_create_nothing.py`` pins the resolvers that made
the directory. THIS FILE DRIVES THE REAL APP AND THE REAL ROUTES, because the
resolvers can be clean while a route still creates something else on the way, and
because the answer ``has_any_network`` gives is the thing the desktop acts on.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from local_operator.network import store, types
from local_operator.server.app import app
from local_operator.server.utils.desktop_mesh import has_any_network

#: A literal, as the sibling catalogue tests use: this is a test token the fixture
#: installs, never a real one (see ``test_desktop_command_catalogue.py``).
TOKEN = "[redacted]"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _tree(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def _settle_filesystem(root: Path, *, quiet_s: float = 0.25, limit_s: float = 15.0) -> None:
    """Wait until this tree STOPS CHANGING, then the caller snapshots it.

    WHY. The library indexer writes under this same root on its own daemon
    threads (`library-indexer`, `library-thumbs`): it opens `library/library.sqlite3`
    (creating `-shm`/`-wal`) and, through `library/index.py`, asks
    `session_files.ledger.refresh` for a session's files ledger
    (`cache/session_files/<sid>.json`). Those writes have nothing to do with the
    route under test, but a snapshot taken mid-pass attributes them to whichever
    route ran next — measured in CI as `/v1/desktop/runtimes created
    ['cache/session_files', …]` while the same test passed 4/4 locally.

    WHAT IT CANNOT MASK. Quiescence is measured BEFORE the before-snapshot, so a
    write the ROUTE performs still happens strictly between the two snapshots and
    is still reported. `test_the_quiescence_barrier_does_not_hide_a_route_write`
    is the control: it creates exactly the shapes this barrier waits for, INSIDE
    the window, and requires the comparison to fail.
    """
    deadline = time.monotonic() + limit_s
    previous = _tree(root)
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(quiet_s)
        current = _tree(root)
        now = time.monotonic()
        if current == previous:
            if now - stable_since >= quiet_s:
                return
        else:
            previous = current
            stable_since = now


def _stop_library_writers(root: Path) -> None:
    """Join only this isolated root's startup workers BEFORE the read baseline.

    A quiet filesystem is not a lifecycle barrier: a paused indexer can open
    SQLite after any quiet interval and create WAL/SHM during an unrelated GET.
    Boot tasks have already finished when this is called, so stop their real
    indexer and thumbnail worker using the production lifecycle. Do not start
    an indexer if this root has none, or stop another test/root's worker. A
    route that starts a writer itself still does so AFTER the baseline and
    fails the unchanged filesystem comparison below.
    """
    from local_operator.library import indexer

    with indexer._INSTANCES_LOCK:
        worker = indexer._INSTANCES.get(str(root.resolve()))
    if worker is None:
        return
    worker.stop()
    assert not worker.running, "isolated-root library indexer did not join"
    assert (
        worker._thumb_thread is None or not worker._thumb_thread.is_alive()
    ), "isolated-root thumbnail worker did not join"


def _same_root(candidate: str | Path, target: Path) -> bool:
    try:
        return Path(candidate).resolve() == target
    except OSError:
        return False


async def _quiesce_boot_index_work(target: Path, limit_s: float = 10.0) -> None:
    """Drain boot prewarm / transcript-index tasks and cancel read-model timers for ``target``."""
    from local_operator.session import index_prewarm, index_read_model, transcript_index

    loop = asyncio.get_running_loop()
    prewarm_tasks = [t for t in list(index_prewarm._TASKS) if t.get_loop() is loop]
    if prewarm_tasks:
        try:
            await asyncio.wait_for(
                asyncio.gather(*prewarm_tasks, return_exceptions=True), timeout=limit_s
            )
        except asyncio.TimeoutError:
            for task in prewarm_tasks:
                task.cancel()
            await asyncio.gather(*prewarm_tasks, return_exceptions=True)

    in_flight = [
        task
        for key, (task_loop, task) in list(transcript_index._IN_FLIGHT.items())
        if task_loop is loop and _same_root(key[0], target)
    ]
    if in_flight:
        try:
            await asyncio.wait_for(
                asyncio.gather(*in_flight, return_exceptions=True), timeout=limit_s
            )
        except asyncio.TimeoutError:
            for task in in_flight:
                task.cancel()
            await asyncio.gather(*in_flight, return_exceptions=True)

    for key in list(index_read_model._TIMERS):
        if _same_root(key[0], target):
            handle = index_read_model._TIMERS.pop(key, None)
            if handle is not None:
                handle.cancel()
    for key in list(index_read_model._PENDING):
        if _same_root(key[0], target):
            index_read_model._PENDING.pop(key, None)


def _stop_boot_read_model_writers(root: Path, portal: Any, *, limit_s: float = 10.0) -> None:
    """Drain boot-scheduled index prewarm and read-model writers for ``root`` ONLY.

    ``TestClient`` lifespan calls ``start_index_prewarm(config_dir)`` eagerly
    before ``yield``. Under CI load, boot sessions (``aida``, ``librarian``)
    can land before ``warm_index_cache`` finishes scanning; the prewarm then
    refreshes their transcript index and arms a 2-second idle timer in
    ``index_read_model._TIMERS`` that spawns ``read-model-<sid>`` mid-sweep,
    creating ``cache/transcript_index/read-models/<sid>/{.build.lock,*.sqlite,
    latest.json}`` inside an unrelated GET's before/after snapshot.

    Runs strictly BEFORE the route baseline and touches only work scoped to
    ``root.resolve()`` on this client's event loop, so any read-model write
    triggered BY a route under test still runs inside that route's window and
    fails the comparison.
    """
    from local_operator.session import index_read_model

    target = root.resolve()
    portal.call(_quiesce_boot_index_work, target, limit_s)

    deadline = time.monotonic() + limit_s
    session_ids: set[str] = set()
    sessions_dir = target / "sessions"
    if sessions_dir.is_dir():
        session_ids.update(p.name for p in sessions_dir.iterdir() if p.is_dir())
    with index_read_model._MEMO_LOCK:
        for key in index_read_model._BUILDING:
            if _same_root(key[0], target):
                session_ids.add(key[1])

    target_thread_names = {f"read-model-{sid}" for sid in session_ids}
    if target_thread_names:
        for thread in list(threading.enumerate()):
            if thread.name in target_thread_names and thread.is_alive():
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)
                assert not thread.is_alive(), f"isolated-root {thread.name} did not join"

    while True:
        with index_read_model._MEMO_LOCK:
            still_building = [
                key for key in index_read_model._BUILDING if _same_root(key[0], target)
            ]
        if not still_building:
            return
        assert (
            time.monotonic() < deadline
        ), f"isolated-root read-model build did not finish: {still_building}"
        time.sleep(0.01)


def _settle_boot_writers(root: Path, client: TestClient) -> None:
    """Await lifespan boot tasks and stop boot-started background writers for ``root``."""
    portal = client.portal
    assert portal is not None
    for task_name in ("aida_boot_task", "librarian_boot_task", "bridge_connector_boot_task"):
        task = getattr(app.state, task_name, None)
        if task is not None:
            portal.call(_settle_boot_task, task)
    org_hub_thread = getattr(app.state, "org_hub_boot_thread", None)
    if org_hub_thread is not None:
        org_hub_thread.join(timeout=10.0)
        assert not org_hub_thread.is_alive(), "org hub boot thread did not join"
    _stop_library_writers(root)
    _stop_boot_read_model_writers(root, portal)


NETWORK = "n_0123456789abcdef01234567"
SELF_DEVICE = "d_" + "a" * 32
PEER_DEVICE = "d_" + "b" * 32
PEER_NAME = "devon"


async def _settle_boot_task(task: asyncio.Task[None]) -> None:
    """Await the app's own background startup task — ON ITS OWN LOOP.

    A plain ``task.result()`` from the test thread would raise (a Task belongs
    to the loop that owns it), so the wait goes through the TestClient's own
    blocking portal, which IS that loop.
    """
    await task


def _isolate(tmp_path: Path, monkeypatch) -> Path:
    """Point the app at a private config root, and return it.

    The config root is read from the environment on every call rather than resolved
    once at import (``paths.config_dir``), so this is enough for a route that builds
    its own root from ``config_dir()`` — which is exactly what the catalogue does.
    """
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    return root


def _record(*, with_peer: bool) -> types.NetworkRecord:
    record = types.NetworkRecord(
        network_id=NETWORK,
        name="home-net",
        epoch=1,
        created_by=SELF_DEVICE,
        self_device_id=SELF_DEVICE,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    if with_peer:
        record.members.append(
            types.MemberRecord(device_id=PEER_DEVICE, name=PEER_NAME, role="drive")
        )
    return record


def test_the_command_catalogue_does_not_create_the_network_plane(tmp_path, monkeypatch) -> None:
    """The reproduction, as a test: this GET created the directory it reported on.

    ``/v1/desktop/commands`` is also the mesh's zero-peer cost gate in reverse — the
    desktop asks for the command list on every launch, so a read that created the
    plane made every install look meshed from its first frame.
    """
    root = _isolate(tmp_path, monkeypatch)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        assert not (root / "network").exists(), "the app's own startup created the plane"
        response = client.get("/v1/desktop/commands", headers=HEADERS)
        assert response.status_code == 200
        assert (root / "network").exists() is False, "the catalogue GET created the network plane"

    # The two spellings of the same lie: the directory, and the answer the desktop's
    # mesh surface keys on.
    assert has_any_network(root) is False


def test_the_mesh_reads_answer_empty_and_create_nothing_on_a_fresh_install(
    tmp_path, monkeypatch
) -> None:
    """The same surface's other reads, pinned against a regression in either direction:
    they must keep answering empty, and they must keep creating nothing.

    ``has_any_network`` is what makes them cheap (no socket, no file); a read that
    created the plane would answer its next poll from a mesh it invented.
    """
    root = _isolate(tmp_path, monkeypatch)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        peers = client.get("/v1/desktop/peers", headers=HEADERS)
        networks = client.get("/v1/desktop/networks", headers=HEADERS)
        assert (peers.status_code, networks.status_code) == (200, 200)
        assert peers.json()["result"]["peers"] == []
        assert networks.json()["result"]["networks"] == []

    assert (root / "network").exists() is False
    assert has_any_network(root) is False


def test_the_other_read_routes_do_not_create_the_run_plane_either(tmp_path, monkeypatch) -> None:
    """THE SWEEP, AS A TEST — and the reason it exists is that the first version of
    this file proved ``0 of N`` for ``network/`` while ``run/`` still grew.

    Measured on a fresh isolated root (review round 1, R1-1): ``GET
    /v1/desktop/info``, ``/networks``, ``/runtimes``, ``/sessions`` and
    ``/sessions/{id}`` created ``run/mobile``, ``run/peers`` and ``run/viewers``,
    because each reached a scan and ``registry.scan`` opened with a mkdir. A fix
    scoped to ``network/`` would have left all five, so the plane this file guards
    is BOTH namespaces.

    Status is deliberately not asserted: the point is the filesystem, and these
    routes answer differently on a machine with no relay, no runtime and no
    session (200 with an empty read, or a refusal sentence). What must hold for
    every one of them is that the tree afterwards is the tree before it.
    """
    root = _isolate(tmp_path, monkeypatch)
    routes = (
        "/v1/desktop/commands",
        "/v1/desktop/info",
        "/v1/desktop/networks",
        "/v1/desktop/peers",
        "/v1/desktop/runtimes",
        "/v1/desktop/sessions",
        # The temporary-chat listing reads the mark, the pass state and the
        # window; it must create none of them (contract §2.2).
        "/v1/desktop/sessions?include_temporary=true",
        "/v1/desktop/sessions/aaaaaaaaaaaa",
    )

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        # THE BOOT'S OWN WORK SETTLES BEFORE THE DELTAS. The lifespan schedules
        # first-run ensures for the built-in assistant AND the Librarian as
        # background tasks — a session build (and the wake-supervisor install
        # behind it) must not hold the daemon's readiness, see
        # `local_operator/server/app.py` — so without this wait their writes can
        # land between a route's before/after snapshots and read as "this READ
        # created a session" when the write came from the boot. Every scheduled
        # ensure count: the Librarian's is the newer one and was the gap that
        # made this sweep flaky. The wait is on the TASK itself, not a clock; a
        # bootstrap that cannot run is a log line in production, and here the
        # absence of a task (older layouts) is fine too.
        _settle_boot_writers(root, client)
        for route in routes:
            # Taken PER ROUTE (review round 4, MINOR-2). Once, a second indexer
            # pass could still land inside a later route's window and read as that
            # route's write; per route bounds the settle to the window it protects.
            # It still cannot mask a route write: quiescence is measured before
            # `before`, and the route's own work happens after it.
            _settle_filesystem(root)
            before = _tree(root)
            client.get(route, headers=HEADERS)
            after = _tree(root)
            assert after == before, f"{route} created {sorted(set(after) - set(before))}"

    assert (root / "network").exists() is False
    assert (root / "run").exists() is False


def test_the_quiescence_barrier_does_not_hide_a_route_write(tmp_path, monkeypatch) -> None:
    """The barrier's own negative control.

    The barrier waits for the tree to stop moving BEFORE the snapshot. If it were
    instead a blanket "ignore anything that appears late", a route that writes
    would pass. Here a write of exactly the shapes the barrier waits for
    (`cache/session_files/<sid>.json`, a library WAL sidecar) is performed inside
    the window, and the same comparison must report it.
    """
    root = _isolate(tmp_path, monkeypatch)
    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        _settle_boot_writers(root, client)
        _settle_filesystem(root)
        before = _tree(root)
        (root / "cache" / "session_files").mkdir(parents=True, exist_ok=True)
        (root / "cache" / "session_files" / "aaaaaaaaaaaa.json").write_text("{}")
        (root / "library").mkdir(parents=True, exist_ok=True)
        (root / "library" / "library.sqlite3-wal").write_bytes(b"")
        (root / "cache" / "transcript_index" / "read-models" / "aaaaaaaaaaaa").mkdir(
            parents=True, exist_ok=True
        )
        (
            root / "cache" / "transcript_index" / "read-models" / "aaaaaaaaaaaa" / "latest.json"
        ).write_text("{}")
        after = _tree(root)
        created = set(after) - set(before)
        assert {
            "cache/session_files/aaaaaaaaaaaa.json",
            "cache/transcript_index/read-models/aaaaaaaaaaaa/latest.json",
        } <= created, f"a write inside the window went unreported: {sorted(created)}"


def test_the_probe_and_the_vocabulary_still_read_a_real_network(tmp_path, monkeypatch) -> None:
    """The fix must not turn an honest probe into a permanently false one.

    A record written by the real writer answers ``True``, and the peer vocabulary the
    catalogue publishes (``/new remote <name>``) comes from that record — the read
    path was always correct; what was wrong was that it could not be reached without
    writing. Asserted THROUGH THE ENDPOINT, because that field is what a renderer
    completes from, and an empty vocabulary is the one answer it cannot guess at.

    Deliberately not asserted here: what the mesh reads answer once a record exists
    but no relay does. That is the refusal ladder's business (a 503 naming the
    remedy), it needs no network plane created or not created to be right, and
    pinning it here would make this file fail for a reason that is not its subject.
    """
    root = _isolate(tmp_path, monkeypatch)
    store.save(_record(with_peer=True), root)

    assert has_any_network(root) is True

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        rows = client.get("/v1/desktop/commands", headers=HEADERS).json()["result"]["commands"]
    remote = next(row for row in rows if row["name"] == "new")
    # Both halves of the vocabulary: the name a person types, then the id as the
    # fallback for a device that was never named (``known_peer_names``).
    assert remote["argument_words"] == [PEER_NAME, PEER_DEVICE]


def test_the_lifecycle_barrier_joins_a_paused_writer_only_for_its_root(
    tmp_path, monkeypatch
) -> None:
    """A writer may make its FIRST SQLite write only after stop is requested.

    A quiet-time guess cannot prove that this write happened before the baseline.
    Joining both real threads can, and must not stop a different root's workers.
    """
    from local_operator.library import indexer

    root = _isolate(tmp_path, monkeypatch)
    other_root = tmp_path / "other-root"
    ready = threading.Barrier(5)  # both workers on both roots, plus this test
    finished: list[tuple[Path, str]] = []

    def paused_write(worker) -> None:
        ready.wait(timeout=10)
        assert worker._stop.wait(10), "test never requested worker shutdown"
        # Real SQLite work, deliberately landing AFTER the stop request. The
        # caller must join it, not just signal stop and take the baseline.
        worker.store.ensure_schema()
        finished.append((worker.config_dir, threading.current_thread().name))

    monkeypatch.setattr(indexer.LibraryIndexer, "_run", paused_write)
    monkeypatch.setattr(indexer.LibraryIndexer, "_run_thumbnails", paused_write)
    target = indexer.ensure_started(root)
    other = indexer.ensure_started(other_root)
    try:
        ready.wait(timeout=10)
        assert not (root / "library" / "library.sqlite3").exists()
        _stop_library_writers(root)
        assert (root / "library" / "library.sqlite3").is_file()
        assert sorted(name for path, name in finished if path == root) == [
            "library-indexer",
            "library-thumbs",
        ]
        assert other.running
        assert other._thumb_thread is not None and other._thumb_thread.is_alive()
        assert not other._stop.is_set()
        assert not target.running
    finally:
        target.stop()
        other.stop()


def test_the_lifecycle_barrier_cancels_boot_read_model_timers_only_for_its_root(
    tmp_path, monkeypatch
) -> None:
    """Boot read-model timers and in-flight builds settle for this root only.

    A timer armed during startup can fire 2 s later inside an unrelated GET.
    The barrier must cancel that timer and join any already-started build
    thread for ``root`` while leaving another root's pending timers intact.
    """
    from local_operator.session import index_read_model

    root = _isolate(tmp_path, monkeypatch)
    other_root = tmp_path / "other-root"
    root_sid = "sid_root_boot"
    other_sid = "sid_other_boot"
    (root / "sessions" / root_sid).mkdir(parents=True, exist_ok=True)
    root_key = (str(root), root_sid)
    other_key = (str(other_root), other_sid)
    fired: list[str] = []
    build_started = threading.Event()
    release_build = threading.Event()
    build_finished = threading.Event()

    def _in_flight_build() -> None:
        with index_read_model._MEMO_LOCK:
            index_read_model._BUILDING.add(root_key)
        build_started.set()
        try:
            assert release_build.wait(timeout=10.0)
            out = root / "cache" / "transcript_index" / "read-models" / root_sid / "latest.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}", encoding="utf-8")
        finally:
            with index_read_model._MEMO_LOCK:
                index_read_model._BUILDING.discard(root_key)
            build_finished.set()

    async def _arm_timers() -> asyncio.TimerHandle:
        loop = asyncio.get_running_loop()
        placeholder: Any = object()
        root_handle = loop.call_later(0.5, lambda: fired.append("root"))
        index_read_model._TIMERS[root_key] = root_handle
        index_read_model._PENDING[root_key] = (root, placeholder, loop)
        index_read_model._TIMERS[other_key] = loop.call_later(60.0, lambda: fired.append("other"))
        index_read_model._PENDING[other_key] = (other_root, placeholder, loop)
        return root_handle

    async def _cleanup_timers() -> None:
        for key in (root_key, other_key):
            handle = index_read_model._TIMERS.pop(key, None)
            if handle is not None:
                handle.cancel()
            index_read_model._PENDING.pop(key, None)

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        portal = client.portal
        assert portal is not None
        _settle_boot_writers(root, client)
        worker = threading.Thread(
            target=_in_flight_build, name=f"read-model-{root_sid}", daemon=True
        )
        releaser = threading.Timer(0.1, release_build.set)
        try:
            # Start the in-flight build thread BEFORE arming the timer so thread
            # startup scheduling cannot race the timer deadline.
            worker.start()
            assert build_started.wait(timeout=5.0)
            root_handle = portal.call(_arm_timers)
            # Release the in-flight build shortly after the barrier starts waiting
            # so the test proves the barrier genuinely joins it rather than racing.
            releaser.start()
            _stop_boot_read_model_writers(root, portal)
            assert build_finished.is_set()
            assert not worker.is_alive()
            assert (
                root / "cache" / "transcript_index" / "read-models" / root_sid / "latest.json"
            ).is_file()
            assert root_handle.cancelled()
            assert root_key not in index_read_model._TIMERS
            assert root_key not in index_read_model._PENDING
            assert other_key in index_read_model._TIMERS
            assert other_key in index_read_model._PENDING
            assert not index_read_model._TIMERS[other_key].cancelled()
            assert fired == []
        finally:
            releaser.cancel()
            release_build.set()
            if worker.is_alive():
                worker.join(timeout=5.0)
            portal.call(_cleanup_timers)
