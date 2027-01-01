"""The store: atomic writes, quarantine, prune, the queue rule, run/peers."""

from __future__ import annotations

import json
import os
import stat
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from local_operator.network import store, types, wire

NETWORK = "n_0123456789abcdef01234567"


def _record(
    network_id: str = NETWORK, name: str = "home-net", epoch: int = 1
) -> types.NetworkRecord:
    return types.NetworkRecord(
        network_id=network_id,
        name=name,
        epoch=epoch,
        created_by="d_" + "a" * 32,
        self_device_id="d_" + "a" * 32,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )


def test_save_and_load_round_trip(root: Path) -> None:
    record = _record()
    path = store.save(record, root)
    assert path.exists()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    loaded = store.load(NETWORK, root)
    assert loaded.name == record.name
    assert loaded.sequence == record.sequence == 1
    # A second save bumps the sequence, which is what epoch broadcasts carry.
    store.save(loaded, root)
    assert store.load(NETWORK, root).sequence == 2


def test_a_write_leaves_no_temporary_behind(root: Path) -> None:
    store.save(_record(), root)
    assert list(store.networks_dir(root).glob(".*")) == []


def test_two_threads_writing_one_record_lose_nothing_and_reverse_nothing(root: Path) -> None:
    """QA round 15, Q15-2: this package serialised READERS and no writers.

    The staging name was ``.{name}.{pid}.tmp``, and ``os.getpid()`` is not unique
    inside a process, so every thread of one process writing a record shared one
    staging file — one thread's ``os.replace`` or its ``finally`` unlink took the
    file away under another's ``os.chmod`` (``FileNotFoundError``, measured on
    ``test_session_plane``), and the body that landed was whichever thread last
    wrote into the shared file rather than whichever last called ``save``.

    The other half of the same fault is the sequence. ``save`` bumped the copy its
    CALLER held, so two writers that had read the same file both stamped the same
    next number: one update vanished with no trace, because nothing on the read
    path can tell a stale write from a fresh one. The two halves are one fault
    because ONE window produces both — the writers share the staging file, and
    neither the bytes nor the counter is serialised.

    SO THE CELL PINS BOTH, deterministically rather than by racing:

    * (a) every write lands, and (b) nothing runs backwards: eight writers must
      stamp eight distinct consecutive numbers, 2..9 from a file primed at 1. A
      pre-fix writer stamps the number its own stale copy implied, so the run
      shows repeats (the lost update) instead;
    * no write may die. The shared staging file took the file away under another
      thread's ``os.chmod``, so writers raise ``FileNotFoundError`` here —
      collected rather than escaping a thread, because an exception raised in a
      pool is how the traceback that motivated this cell got lost.

    The barrier puts every writer on the same stale copy — not a widened window
    but the exact state a relay thread and the CLI hold.
    """
    writers = 8
    # Prime the file at sequence 1: every writer's copy is loaded from it, so the
    # stamps below must be 2..9 rather than 1..8.
    store.save(_record(), root)
    barrier = threading.Barrier(writers, timeout=30)
    guard = threading.Lock()
    stamped: list[int] = []
    errors: list[BaseException] = []

    def write_one() -> None:
        try:
            record = store.load(NETWORK, root)
            barrier.wait()
            store.save(record, root)
            # ``save`` stamps the sequence ON the caller's record, which is what
            # the relay carries into an epoch broadcast (`relay.py`, net_epoch).
            with guard:
                stamped.append(record.sequence)
        except BaseException as exc:  # noqa: BLE001 - the assertion is the report
            with guard:
                errors.append(exc)

    threads = [
        threading.Thread(target=write_one, name=f"mesh-store-writer-{index}")
        for index in range(writers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "a writer never returned"
    # ONE assertion for both halves, so a pre-fix run reports the whole fault
    # rather than whichever half it reached first: no write may die, and the
    # writers that did land must have stamped 2..9 with no repeat.
    assert (errors, sorted(stamped)) == ([], list(range(2, writers + 2))), (
        "eight threads writing one record must all land, each on the file it "
        f"replaced: {len(errors)} raised "
        f"{sorted({type(exc).__name__ for exc in errors})}, and those that landed stamped "
        f"{sorted(stamped)} rather than {list(range(2, writers + 2))}"
    )
    assert store.load(NETWORK, root).sequence == writers + 1


def test_mutate_reads_after_the_lock_and_cannot_ride_an_earlier_write(root: Path) -> None:
    """``mutate`` is the read-modify-write the store's lock alone could not give.

    The lock serialises writers, and a caller's own ``load`` → mutate → ``save`` is
    a LONGER span than one write: measured on the pair listener, the record is read,
    a human is asked to compare a code, and the admission is written back minutes
    later from that copy — reverting whatever the heartbeat, a membership pull or a
    peer's rotation wrote meanwhile, with a HIGHER sequence on the reverted file.

    So the cell pins the property rather than a race: a body's read happens AFTER
    the lock is taken, which is what makes a second read-modify-write of the same
    record see the first one's write. Nested here in one thread — the same sequence
    two relay threads get, without the timing that makes a racing cell flaky — and
    the two appends must BOTH be on disk at the end. Pre-fix there is nothing to
    call: the shape in use was ``load`` beside ``save``, and the second read would
    hand back the state the first write replaced.
    """
    store.save(_record(), root)
    with store.mutate(NETWORK, root) as first:
        first.removed_ids.append("d_first")
        store.save(first, root)
        with store.mutate(NETWORK, root) as second:
            assert second.removed_ids == ["d_first"], "a read inside the lock sees the write"
            second.removed_ids.append("d_second")
            store.save(second, root)
    final = store.load(NETWORK, root)
    assert final.removed_ids == ["d_first", "d_second"]


def test_threads_that_read_modify_write_through_mutate_lose_nothing(root: Path) -> None:
    """Six threads appending one row each: all six must be on disk at the end.

    The sibling cell above races ``save`` and pins the sequence; this one races the
    whole read-modify-write, which is the span a relay thread actually holds. The
    barrier puts every writer at its own read at the same instant, and what makes the
    cell deterministic is that ``mutate`` refuses to let two of them overlap: the
    second is still waiting for the lock when the first writes, so it reads the
    first's row rather than the file the first replaced.

    Passing this cell does NOT prove the record cannot be written concurrently —
    only that the writers that go through ``mutate`` do not lose each other's edits.
    """
    store.save(_record(), root)
    writers = 6
    barrier = threading.Barrier(writers, timeout=30)
    guard = threading.Lock()
    errors: list[BaseException] = []

    def append_one(index: int) -> None:
        try:
            barrier.wait()
            with store.mutate(NETWORK, root) as record:
                record.removed_ids.append(f"d_{index}")
                store.save(record, root)
        except BaseException as exc:  # noqa: BLE001 - the assertion is the report
            with guard:
                errors.append(exc)

    threads = [
        threading.Thread(target=append_one, args=(index,), name=f"mesh-rmw-{index}")
        for index in range(writers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "a writer never returned"
    assert errors == [], f"{len(errors)} writer(s) raised: {errors[:2]}"
    assert sorted(store.load(NETWORK, root).removed_ids) == [
        f"d_{index}" for index in range(writers)
    ]


def test_one_lock_per_target_is_released_and_not_leaked(root: Path) -> None:
    """The registry of write locks must not grow with the traffic.

    The outbox queues write one file PER FRAME, so an entry kept per target ever
    written would be a leak proportional to the messages sent — which is why the
    entry is dropped as its last user leaves rather than kept for the process.
    """
    assert store._WRITE_LOCKS == {}
    for index in range(20):
        store.enqueue_frame(
            "d_" + "b" * 32, {"op": "net_epoch", "epoch": index}, removed=False, root=root
        )
    assert store._WRITE_LOCKS == {}, "every lock must go when its last writer has"


def test_an_invite_token_arrives_by_rename_and_is_never_partial(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token is a BEARER CREDENTIAL, and it used to be written in place.

    ``path.write_text`` created it at the umask's mode and chmodded afterwards, so
    for the length of the write the token was readable to other local users and a
    reader could observe a truncated one. It now stages beside its target and
    renames in, which is pinned here by the rename itself rather than by the final
    mode: the mode is 0600 either way, and the window is the whole point.
    """
    renames: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy(source: Any, destination: Any, *args: Any, **kwargs: Any) -> None:
        renames.append((os.fspath(source), os.fspath(destination)))
        real_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", spy)
    path = store.save_invite_token("inv_round_trip", "tok-abc", root)
    assert path.read_text(encoding="utf-8") == "tok-abc\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [destination for _source, destination in renames] == [
        os.fspath(path)
    ], "the token must be renamed into place, never written at the target path"
    source = renames[0][0]
    assert os.path.dirname(source) == os.path.dirname(
        os.fspath(path)
    ), "staging beside the target is what makes the rename atomic"
    assert list(store.outbox_dir(root).glob(".*")) == []


def test_secrets_round_trip_and_keep_exactly_one_generation(root: Path) -> None:
    state = types.SecretState(network_id=NETWORK, epoch=1, secret=wire.b64u(b"a" * 32))
    store.save_secrets(state, root)
    assert store.load_secrets(NETWORK, root).secret == state.secret
    state.rotate(wire.b64u(b"b" * 32), 2)
    store.save_secrets(state, root)
    reloaded = store.load_secrets(NETWORK, root)
    assert (reloaded.epoch, reloaded.secret) == (2, wire.b64u(b"b" * 32))
    assert (reloaded.previous_epoch, reloaded.previous_secret) == (1, wire.b64u(b"a" * 32))
    state.rotate(wire.b64u(b"c" * 32), 3)
    store.save_secrets(state, root)
    third = store.load_secrets(NETWORK, root)
    # A third epoch is dropped: the claim is "two, never more", and it is asserted.
    assert third.previous_epoch == 2
    assert third.previous_secret == wire.b64u(b"b" * 32)


def test_a_corrupt_record_is_quarantined_not_deleted(root: Path) -> None:
    """A membership list is the one file a mistake must not quietly reinterpret, so
    an unparsable record is SET ASIDE and reported, never dropped."""
    store.save(_record(), root)
    store.save(_record("n_ffffffffffffffffffffffff", name="other"), root)
    broken = store.record_path("n_ffffffffffffffffffffffff", root)
    broken.write_text("{not json", encoding="utf-8")
    listed = store.list_networks(root)
    assert [record.network_id for record in listed] == [NETWORK]
    assert broken.with_name(broken.name + store.CORRUPT_SUFFIX).exists()
    assert not broken.exists()


def test_a_record_with_the_wrong_shape_is_quarantined_too(root: Path) -> None:
    path = store.record_path("n_ffffffffffffffffffffffff", root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"network_id": "n_x", "members": "not-a-list"}), encoding="utf-8")
    assert store.list_networks(root) == []
    assert path.with_name(path.name + store.CORRUPT_SUFFIX).exists()


# ---------------------------------------------------------------------------
# GH #6216: transient OSError is NOT corruption, and never loses membership
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_store_read_caches() -> Iterator[None]:
    store._JSON_FILE_CACHE.clear()
    pools = [getattr(store, name, None) for name in ("_LAST_GOOD_JSON", "_LAST_GOOD_LISTINGS")]
    for pool in pools:
        if pool is not None:
            pool.clear()
    yield
    store._JSON_FILE_CACHE.clear()
    for pool in pools:
        if pool is not None:
            pool.clear()


def _inject_read_errors(
    monkeypatch: pytest.MonkeyPatch,
    fail: Callable[[Path, int], BaseException | None],
) -> dict[Path, int]:
    """Run ``fail(path, nth_read)`` before real ``Path.read_text`` and raise what it returns."""
    real_read_text = Path.read_text
    counts: dict[Path, int] = {}

    def fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        n = counts.get(self, 0) + 1
        counts[self] = n
        err = fail(self, n)
        if err is not None:
            raise err
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return counts


def _corrupt_files(root: Path) -> list[Path]:
    networks = store.networks_dir(root)
    # Literal "*.corrupt" (store.CORRUPT_SUFFIX): explicit non-wildcard suffix so
    # the affected-tests tree scanner does not count it as an unfiltered "*" walk.
    return sorted(networks.glob("*.corrupt")) if networks.is_dir() else []


def _save_with_peer(root: Path) -> types.NetworkRecord:
    record = _record()
    record.members.append(types.MemberRecord(device_id="d_" + "b" * 32, name="peer", role="member"))
    store.save(record, root)
    return record


def test_transient_oserror_on_first_read_retries_and_never_quarantines(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One Windows sharing violation on open must retry, never rename to ``.corrupt``."""
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    before = target.stat()
    counts = _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == target and n == 1
            else None
        ),
    )
    listed = store.list_networks(root)
    assert [r.network_id for r in listed] == [NETWORK]
    assert counts[target] == 2, "the transient failure must trigger a retry read"
    assert target.exists(), "record must stay in place"
    assert _corrupt_files(root) == []
    after = target.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_size) == (
        before.st_ino,
        before.st_mtime_ns,
        before.st_size,
    )
    assert capsys.readouterr().err == ""


def test_persistent_oserror_is_not_cached_and_recovers_with_unchanged_stat(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed read must never be cached by stat signature (cold cache) nor move the file."""
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    store._JSON_FILE_CACHE.clear()
    locked = True
    before = target.stat()
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == target and locked
            else None
        ),
    )
    first = store.list_networks(root)
    assert first == []  # cold process, no prior good copy — honest empty, NOT quarantine
    assert target.exists() and _corrupt_files(root) == []

    # Clear the lock WITHOUT touching the file: stat signature (mtime, size, inode) is unchanged.
    locked = False
    unlocked_stat = target.stat()
    assert (
        unlocked_stat.st_ino,
        unlocked_stat.st_mtime_ns,
        unlocked_stat.st_size,
    ) == (before.st_ino, before.st_mtime_ns, before.st_size)
    second = store.list_networks(root)
    assert [r.network_id for r in second] == [NETWORK]

    # Warm-cache half: with a populated stat cache, a subsequent read lock still serves the record.
    locked = True
    third = store.list_networks(root)
    assert [r.network_id for r in third] == [NETWORK]
    assert target.exists() and _corrupt_files(root) == []


def test_list_networks_uses_last_known_good_only_on_oserror(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock outlasting retries keeps serving last-known-good (not just the stat cache)."""
    original = _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]
    # Force subsequent reads past the stat-validated cache so last-known-good itself is tested.
    store._JSON_FILE_CACHE.clear()
    locked = True
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == target and locked
            else None
        ),
    )
    during = store.list_networks(root)
    assert [r.network_id for r in during] == [NETWORK]
    assert during[0].epoch == original.epoch
    assert target.exists() and _corrupt_files(root) == []

    # Recovery picks up a newer write on disk rather than sticking to last-known-good.
    locked = False
    newer = store.load(NETWORK, root)
    newer.name = "renamed-after-lock"
    store.save(newer, root)
    after = store.list_networks(root)
    assert [r.name for r in after] == ["renamed-after-lock"]


def test_relay_authority_fails_closed_during_lock_and_recovers_unchanged(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Authority paths never serve last-good on lock: fail closed busy, never not_a_member.

    Display ``list_networks`` still serves last-known-good so status listings keep
    the membership visible; authority readers retry then fail closed until disk
    is readable again.
    """
    from local_operator.network import authorizer as az
    from local_operator.network.relay import StoreView

    original = _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    peer_id = "d_" + "b" * 32

    class _Audit:
        def __init__(self) -> None:
            self.events: list[Any] = []

        def record(self, event: Any) -> None:
            self.events.append(event)

    audit = _Audit()
    auth = az.Authorizer(StoreView(root), audit)
    ctx = types.LinkContext(
        link_id="l1",
        device_id=peer_id,
        instance_id="i_1",
        network_id=NETWORK,
        epoch=original.epoch,
        capabilities=frozenset({"list", "view"}),
        phase="member",
        peer_addr="127.0.0.1:1",
    )
    granted = auth.check(ctx, {"op": "net_member_list", "epoch": original.epoch})
    assert granted.action == "net_member_list"
    # Prime display last-good too: authority readers must NOT consult even a warm pool.
    assert len(store.list_networks(root)) == 1
    store._JSON_FILE_CACHE.clear()
    ctl = {"locked": True}
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == target and ctl["locked"]
            else None
        ),
    )
    # Display listing keeps membership from last-known-good and never quarantines.
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    for reader in (
        lambda: store.load(NETWORK, root),
        lambda: store.load_raw(NETWORK, root),
        lambda: StoreView(root).network(NETWORK),
    ):
        with pytest.raises(OSError) as raised:
            reader()
        assert not isinstance(raised.value, FileNotFoundError)

    view = StoreView(root)
    assert view.raw_network(NETWORK) is None, "raw authority view must fail closed on lock"

    for op in ("net_member_list", "net_catalog"):
        with pytest.raises(az.Refusal) as refused:
            auth.check(ctx, {"op": op, "epoch": original.epoch})
        assert refused.value.code == "busy"
        assert refused.value.code != "not_a_member"
    assert [e.cause for e in audit.events] == ["busy", "busy"]
    assert not [e for e in audit.events if getattr(e, "cause", None) == "not_a_member"]
    assert target.exists() and _corrupt_files(root) == []

    # Clear lock without touching the file: fresh authority read serves immediately.
    ctl["locked"] = False
    assert view.network(NETWORK) is not None
    assert view.raw_network(NETWORK) is not None
    assert store.load(NETWORK, root).network_id == NETWORK
    assert auth.check(ctx, {"op": "net_member_list", "epoch": original.epoch}).action == (
        "net_member_list"
    )


def test_deleted_network_is_never_resurrected_from_last_known_good(root: Path) -> None:
    """Deletion (``forget``/unlink) is FileNotFoundError, never a lock — it must win."""
    from local_operator.network import authorizer as az
    from local_operator.network.relay import StoreView

    original = _save_with_peer(root)
    store.save_secrets(
        types.SecretState(network_id=NETWORK, epoch=1, secret=wire.b64u(b"k" * 32)), root
    )
    assert store.load(NETWORK, root).network_id == NETWORK
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    removed = store.forget(NETWORK, root)
    assert len(removed) == 2
    store._JSON_FILE_CACHE.clear()
    assert store.list_networks(root) == []
    with pytest.raises(FileNotFoundError):
        store.load(NETWORK, root)
    assert StoreView(root).network(NETWORK) is None

    audit_events: list[Any] = []

    class _Audit:
        def record(self, event: Any) -> None:
            audit_events.append(event)

    auth = az.Authorizer(StoreView(root), _Audit())
    ctx = types.LinkContext(
        link_id="l1",
        device_id="d_" + "b" * 32,
        instance_id="i_1",
        network_id=NETWORK,
        epoch=original.epoch,
        capabilities=frozenset({"list", "view"}),
        phase="member",
        peer_addr="127.0.0.1:1",
    )
    with pytest.raises(az.Refusal) as refusal:
        auth.check(ctx, {"op": "net_member_list", "epoch": original.epoch})
    assert refusal.value.code == "not_a_member"
    assert _corrupt_files(root) == []

    # Second network deleted by bare unlink (not through ``forget``).
    other_id = "n_ffffffffffffffffffffffff"
    store.save(_record(other_id, name="second"), root)
    assert store.load(other_id, root).network_id == other_id
    store.record_path(other_id, root).unlink()
    store._JSON_FILE_CACHE.clear()
    assert [r.network_id for r in store.list_networks(root)] == []


def test_load_raw_never_returns_last_good_for_corrupt_bytes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Last-known-good is strictly for ``OSError`` \u2014 never for decode/schema failure."""
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    primed = store.load_raw(NETWORK, root)
    assert primed is not None and primed["network_id"] == NETWORK
    assert len(store.list_networks(root)) == 1

    # Corrupt JSON on disk (even with stat cache forced cold): load_raw returns None,
    # never the primed dict; list_networks quarantines rather than serving stale rows.
    target.write_text('{"network_id": "n_bad", broken', encoding="utf-8")
    store._JSON_FILE_CACHE.clear()
    assert store.load_raw(NETWORK, root) is None
    assert store.list_networks(root) == []
    assert target.with_name(target.name + store.CORRUPT_SUFFIX).exists()

    # Schema-invalid JSON object also never falls back to last-known-good.
    other = store.record_path("n_ffffffffffffffffffffffff", root)
    store.save(_record("n_ffffffffffffffffffffffff", name="second"), root)
    assert store.load("n_ffffffffffffffffffffffff", root).name == "second"
    other.write_text(json.dumps({"network_id": "n_x", "members": 5}), encoding="utf-8")
    store._JSON_FILE_CACHE.clear()
    assert store.list_networks(root) == []
    assert other.with_name(other.name + store.CORRUPT_SUFFIX).exists()


def test_filenotfound_between_stat_and_open_is_absent_and_not_retried(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file unlinked between ``stat`` and ``open`` raises FileNotFoundError on ``read_text``.

    That is absence, NOT a sharing lock: no retry sleeps and no last-known-good resurrection.
    """
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    assert store.load(NETWORK, root).network_id == NETWORK
    store._JSON_FILE_CACHE.clear()
    counts = _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            FileNotFoundError(2, "No such file or directory", os.fspath(p)) if p == target else None
        ),
    )
    assert store.list_networks(root) == []
    assert counts[target] == 1, "FileNotFoundError must not be retried like a lock"
    assert target.exists(), "injection must not delete the real file on disk"
    assert _corrupt_files(root) == []


def test_corrupt_json_quarantine_names_exception_and_leaks_no_content(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    secret_marker = "SUPER-SECRET-NETWORK-KEY-DO-NOT-LEAK"
    broken_body = '{"key": "' + secret_marker + '", broken json'
    target.write_text(broken_body, encoding="utf-8")
    store._JSON_FILE_CACHE.clear()
    assert store.list_networks(root) == []
    corrupt = target.with_name(target.name + store.CORRUPT_SUFFIX)
    assert corrupt.exists() and not target.exists()
    assert corrupt.read_text(encoding="utf-8") == broken_body
    err = capsys.readouterr().err
    assert "JSONDecodeError" in err
    assert target.name in err and corrupt.name in err
    assert secret_marker not in err and "broken json" not in err


def test_invalid_utf8_record_is_real_decode_failure_and_quarantined(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    target.write_bytes(b'{"name": "\xff\xfe invalid utf8", "network_id": ')
    store._JSON_FILE_CACHE.clear()
    assert store.list_networks(root) == []
    assert target.with_name(target.name + store.CORRUPT_SUFFIX).exists()
    assert "UnicodeDecodeError" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("body", "expected_class"),
    [
        ("[1, 2]", "ValueError"),
        ('"str"', "ValueError"),
        ("123", "ValueError"),
        (json.dumps({"network_id": NETWORK, "name": "x", "members": 5}), "TypeError"),
        (json.dumps({"network_id": "n_x", "members": "not-a-list"}), "TypeError"),
    ],
)
def test_non_dict_and_schema_invalid_quarantine_only_after_fresh_reread(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    body: str,
    expected_class: str,
) -> None:
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    target.write_text(body, encoding="utf-8")
    store._JSON_FILE_CACHE.clear()
    counts = _inject_read_errors(monkeypatch, lambda p, n: None)
    assert store.list_networks(root) == []
    assert counts[target] >= 2, "must re-read fresh from disk before quarantining"
    corrupt = target.with_name(target.name + store.CORRUPT_SUFFIX)
    assert corrupt.exists() and not target.exists()
    assert corrupt.read_text(encoding="utf-8") == body
    err = capsys.readouterr().err
    assert expected_class in err


def test_decode_failure_not_quarantined_when_replaced_before_reread(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Race with a concurrent atomic writer: our read saw torn/stale bytes, but by quarantine
    time ``os.replace`` has already landed valid JSON — the new valid file must survive.
    """
    _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    store._JSON_FILE_CACHE.clear()
    replacement = _record(name="replacement-net", epoch=3)
    payload = replacement.to_json()

    real_read_text = Path.read_text
    calls = 0

    def racing_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal calls
        if self == target:
            calls += 1
            if calls == 1:
                staged = target.with_name(".external-writer.tmp")
                staged.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(staged, target)
                return "{not json"  # stale/partial bytes our first read raced with
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", racing_read_text)
    listed = store.list_networks(root)
    assert calls >= 2, "pre-quarantine fresh re-read must run"
    assert [r.name for r in listed] == ["replacement-net"]
    assert listed[0].epoch == 3
    assert target.exists(), "concurrently replaced valid file must NOT be moved to .corrupt"
    assert _corrupt_files(root) == []
    assert capsys.readouterr().err == ""


def test_decode_failure_then_fresh_reread_oserror_still_never_quarantines(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First read fails decode, pre-quarantine re-read hits a lock: neither is proof on disk."""
    original = _save_with_peer(root)
    target = store.record_path(NETWORK, root)
    assert store.list_networks(root)[0].network_id == NETWORK  # prime last-known-good
    store._JSON_FILE_CACHE.clear()

    real_read_text = Path.read_text
    calls = 0

    def flaky_then_locked(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal calls
        if self == target:
            calls += 1
            if calls == 1:
                return "{not json"
            raise PermissionError(13, "Permission denied", os.fspath(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_then_locked)
    listed = store.list_networks(root)
    assert [r.network_id for r in listed] == [original.network_id]
    assert target.exists() and _corrupt_files(root) == []


def test_load_secrets_and_require_secrets_retry_then_fail_closed_on_lock(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_hex = wire.b64u(b"s" * 32)
    store.save_secrets(types.SecretState(network_id=NETWORK, epoch=2, secret=secret_hex), root)
    secrets_file = store.secrets_path(NETWORK, root)

    # Cold single transient PermissionError: retried, never misreported as missing secrets.
    store._JSON_FILE_CACHE.clear()
    cold = _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == secrets_file and n == 1
            else None
        ),
    )
    assert store.load_secrets(NETWORK, root).secret == secret_hex
    assert cold[secrets_file] == 2

    # Persistent lock beyond retries after a prior good read: NEVER serve stale key.
    store._JSON_FILE_CACHE.clear()
    ctl = {"locked": True}
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == secrets_file and ctl["locked"]
            else None
        ),
    )
    with pytest.raises(OSError) as raised:
        store.load_secrets(NETWORK, root)
    assert isinstance(raised.value, store.NetworkStoreBusyError)
    assert isinstance(raised.value, OSError) and raised.value.errno is None
    assert str(secrets_file) not in str(raised.value)
    # require_secrets keeps its closed MeshRefusal set (resume maps it); locks
    # raise path-free OSError, never no_network_secret and never MeshRefusal(busy).
    with pytest.raises(OSError) as req_lock:
        store.require_secrets(NETWORK, root)
    assert isinstance(req_lock.value, store.NetworkStoreBusyError)
    assert isinstance(req_lock.value, OSError) and req_lock.value.errno is None
    assert not isinstance(req_lock.value, types.MeshRefusal)
    assert str(secrets_file) not in str(req_lock.value)
    assert secrets_file.exists()
    assert _corrupt_files(root) == []

    ctl["locked"] = False
    assert store.require_secrets(NETWORK, root).secret == secret_hex


def test_secrets_cold_persistent_lock_is_not_filenotfound_and_deletion_still_wins(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_hex = wire.b64u(b"t" * 32)
    store.save_secrets(types.SecretState(network_id=NETWORK, epoch=1, secret=secret_hex), root)
    secrets_file = store.secrets_path(NETWORK, root)

    # Never read in this process: persistent lock raises OSError, NOT FileNotFoundError.
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p)) if p == secrets_file else None
        ),
    )
    with pytest.raises(OSError) as raised:
        store.load_secrets(NETWORK, root)
    assert not isinstance(raised.value, FileNotFoundError)
    assert isinstance(raised.value, store.NetworkStoreBusyError)
    assert str(secrets_file) not in str(raised.value)
    with pytest.raises(OSError) as req_lock:
        store.require_secrets(NETWORK, root)
    assert isinstance(req_lock.value, store.NetworkStoreBusyError)
    assert not isinstance(req_lock.value, (FileNotFoundError, types.MeshRefusal))
    assert str(secrets_file) not in str(req_lock.value)

    # Genuine deletion after reads happened still makes the secret absent.
    monkeypatch.undo()
    assert store.load_secrets(NETWORK, root).secret == secret_hex  # populate last-good
    secrets_file.unlink()
    store._JSON_FILE_CACHE.clear()
    with pytest.raises(FileNotFoundError):
        store.load_secrets(NETWORK, root)
    with pytest.raises(types.MeshRefusal) as refusal:
        store.require_secrets(NETWORK, root)
    assert refusal.value.code == "no_network_secret"


def test_queued_frames_never_unlinks_or_serves_stale_on_transient_oserror(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device_id = "d_" + "b" * 32
    store.enqueue_frame(device_id, {"op": "net_epoch", "epoch": 7}, removed=False, root=root)
    frame_path = sorted(store.peer_outbox_dir(device_id, root).glob("*.frame"))[0]
    # Prime once so last-known-good knows the frame too — it must still NOT be served on OSError.
    assert len(store.queued_frames(device_id, root)) == 1
    store._JSON_FILE_CACHE.clear()

    locked = True
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p == frame_path and locked
            else None
        ),
    )
    assert store.queued_frames(device_id, root) == []
    assert frame_path.exists(), "a sharing lock must never cause an outbox frame to be unlinked"

    locked = False
    recovered = store.queued_frames(device_id, root)
    assert len(recovered) == 1 and recovered[0][1]["epoch"] == 7


def test_pending_loaders_never_quarantine_or_serve_last_good_on_oserror(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = types.PendingPairing(
        invite_id="inv_lock_test",
        network_id=NETWORK,
        network_name="home-net",
        joiner_device_id="d_" + "c" * 32,
        joiner_name="joiner",
        sas="123456",
        fingerprint="fp",
        expires_at=time_now() + 600,
    )
    decision = types.PairDecision(invite_id="inv_lock_test", decision="admit", matched=True)
    store.save_pending_pairing(pending, root)
    store.save_pair_decision(decision, root)
    p_path = store.pending_path("inv_lock_test", root)
    d_path = store.decision_path("inv_lock_test", root)
    assert store.pending_pairing("inv_lock_test", root) is not None
    assert store.pair_decision("inv_lock_test", root) is not None
    store._JSON_FILE_CACHE.clear()

    locked = True
    _inject_read_errors(
        monkeypatch,
        lambda p, n: (
            PermissionError(13, "Permission denied", os.fspath(p))
            if p in (p_path, d_path) and locked
            else None
        ),
    )
    # Non-listing loaders never serve last-good and NEVER quarantine on a lock.
    assert store.pending_pairing("inv_lock_test", root) is None
    assert store.pair_decision("inv_lock_test", root) is None
    assert p_path.exists() and d_path.exists()
    assert list(store.pending_dir(root).glob("*.corrupt")) == []  # store.CORRUPT_SUFFIX

    locked = False
    got_pending = store.pending_pairing("inv_lock_test", root)
    got_decision = store.pair_decision("inv_lock_test", root)
    assert got_pending is not None and got_pending.invite_id == "inv_lock_test"
    assert got_decision is not None and got_decision.decision == "admit"


def test_list_networks_survives_stat_and_scandir_oserror_without_raising(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_with_peer(root)
    directory = store.networks_dir(root)
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    real_scandir = os.scandir
    mode = "entry_stat"

    class _Entry:
        def __init__(self, entry: Any) -> None:
            self.name = entry.name
            self.path = entry.path

        def stat(self) -> os.stat_result:
            raise PermissionError(13, "Permission denied", self.path)

    @contextmanager
    def fake_scandir(path: Any) -> Iterator[Any]:
        # ``os.scandir`` also accepts an int dir-fd (used by pytest/tmp_path cleanup).
        if not isinstance(path, (str, os.PathLike)) or os.fspath(path) != os.fspath(directory):
            with real_scandir(path) as it:
                yield list(it)
            return
        if mode == "scandir":
            raise PermissionError(13, "Permission denied", os.fspath(path))
        if mode == "missing_dir":
            raise FileNotFoundError(2, "No such file or directory", os.fspath(path))
        with real_scandir(path) as it:
            entries = list(it)
        yield [_Entry(e) for e in entries]

    monkeypatch.setattr(os, "scandir", fake_scandir)

    # 1. DirEntry.stat() PermissionError with prior last-good: record still listed.
    mode = "entry_stat"
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    # 2. Directory scandir PermissionError: last-good listing, never raises.
    mode = "scandir"
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    # 3. scandir locked but files readable: fresh-reads them from disk via stat existence.
    last_good = getattr(store, "_LAST_GOOD_JSON", None)
    saved_good = dict(last_good) if last_good is not None else {}
    if last_good is not None:
        last_good.clear()
    store._JSON_FILE_CACHE.clear()
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]
    assert _corrupt_files(root) == []

    # With both scandir and file reads locked and no last-good: [] rather than raising.
    if last_good is not None:
        last_good.clear()
    store._JSON_FILE_CACHE.clear()
    with monkeypatch.context() as sub:
        sub.setattr(
            Path,
            "read_text",
            lambda self, *a, **k: (_ for _ in ()).throw(
                PermissionError(13, "Permission denied", os.fspath(self))
            ),
        )
        store._JSON_FILE_CACHE.clear()
        assert store.list_networks(root) == []
        assert _corrupt_files(root) == []
        store._JSON_FILE_CACHE.clear()
    if last_good is not None:
        last_good.update(saved_good)

    # 4. Directory genuinely gone: absent even with last-good populated.
    mode = "missing_dir"
    assert store.list_networks(root) == []


def test_concurrent_replace_and_sharing_lock_windows_never_quarantine(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Threaded stress: real staged ``os.replace`` writers plus Windows-style lock windows.

    Phase 1 is barrier-synchronised so every reader provably overlaps a sustained
    ``PermissionError`` window (deterministic, not timing-luck); phase 2 hammers
    ``save``/``save_secrets`` while readers list and load through lock windows.
    """
    peer_id = "d_" + "b" * 32
    rec = _record()
    rec.members.append(types.MemberRecord(device_id=peer_id, name="peer", role="member"))
    store.save(rec, root)
    store.save_secrets(
        types.SecretState(network_id=NETWORK, epoch=1, secret=wire.b64u(b"k" * 32)), root
    )
    target = store.record_path(NETWORK, root)
    secrets_file = store.secrets_path(NETWORK, root)

    # Prime last-known-good the way an already-running relay has.
    assert len(store.list_networks(root)) == 1
    store.load(NETWORK, root)
    store.load_secrets(NETWORK, root)

    lock_active = threading.Event()
    all_locked = threading.Event()
    done = threading.Event()
    counter_lock = threading.Lock()
    lock_reads = 0

    real_read_text = Path.read_text

    def sharing_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal lock_reads
        if self in (target, secrets_file) and lock_active.is_set():
            with counter_lock:
                lock_reads += 1
                n = lock_reads
            if all_locked.is_set() or n % 2 == 1:
                raise PermissionError(13, "Permission denied", os.fspath(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", sharing_read_text)

    n_readers = 3
    barrier = threading.Barrier(n_readers + 1, timeout=30)
    phase2_barrier = threading.Barrier(n_readers + 1, timeout=30)
    errors: list[BaseException] = []
    locked_results: list[list[str]] = []

    authority_lock_failures = [0]

    def check_authority(fn: Callable[[], Any]) -> None:
        try:
            value = fn()
        except FileNotFoundError as exc:
            raise AssertionError("transient lock misreported as FileNotFoundError") from exc
        except OSError:
            with counter_lock:
                authority_lock_failures[0] += 1
            return
        assert getattr(value, "network_id", NETWORK) == NETWORK

    def reader(index: int) -> None:
        try:
            # Phase 1: sustained lock while all readers read before meeting the barrier.
            listed = store.list_networks(root)
            with counter_lock:
                locked_results.append([r.network_id for r in listed])
            check_authority(lambda: store.load(NETWORK, root))
            check_authority(lambda: store.load_secrets(NETWORK, root))
            barrier.wait()  # all readers have completed locked reads; lock still held
            # Phase 2: bounded 25 rounds each while writer does atomic replaces.
            for _ in range(25):
                for row in store.list_networks(root):
                    assert row.network_id == NETWORK
                    assert row.name.startswith("home-net")
                check_authority(lambda: store.load(NETWORK, root))
                check_authority(lambda: store.load_secrets(NETWORK, root))
            phase2_barrier.wait()
        except BaseException as exc:  # noqa: BLE001 - reported in the main assertion below
            with counter_lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=reader, args=(i,), name=f"store-read-lock-{i}")
        for i in range(n_readers)
    ]
    store._JSON_FILE_CACHE.clear()
    all_locked.set()
    lock_active.set()
    for t in threads:
        t.start()
    writer_writes = 0
    try:
        # Readers reach the barrier only AFTER finishing their locked reads, so this
        # rendezvous proves every reader completed phase 1 under ``all_locked``.
        barrier.wait()
        assert all_locked.is_set()
        all_locked.clear()
        for i in range(80):
            lock_active.set()
            try:
                # ``mutate`` -> ``load`` now fails closed (PermissionError) on a
                # locked read instead of writing back stale last-good: retry next
                # lock window exactly as a real writer retries a sharing lock.
                with store.mutate(NETWORK, root) as current:
                    current.name = f"home-net-{i % 3}"
                writer_writes += 1
            except PermissionError:
                pass
            lock_active.clear()
        lock_active.clear()
        phase2_barrier.wait()
    finally:
        lock_active.clear()
        done.set()
        for t in threads:
            t.join(timeout=30)

    assert writer_writes > 0, "writer must complete real atomic updates outside locks"
    assert not any(t.is_alive() for t in threads), "a reader never returned"
    assert errors == [], f"readers raised during transient locks: {errors[:3]!r}"
    assert lock_reads > 0, "lock injection must actually have fired"
    assert (
        authority_lock_failures[0] > 0
    ), "sustained lock windows must have exercised authority fail-closed paths"
    assert len(locked_results) == n_readers
    assert all(
        ids == [NETWORK] for ids in locked_results
    ), f"membership disappeared during a transient lock: {locked_results}"
    assert _corrupt_files(root) == [], "transient locks must never produce .corrupt files"
    assert target.exists()
    final = store.load(NETWORK, root)
    assert final.network_id == NETWORK and final.name.startswith("home-net")


def test_last_good_pool_holds_only_list_network_record_entries(root: Path) -> None:
    """M2: ``.frame``/pending/secret reads never write to or evict last-good records."""
    _save_with_peer(root)
    rec_path = store.record_path(NETWORK, root)
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]

    pool = getattr(store, "_LAST_GOOD_JSON", None)
    assert pool is not None

    # 520 queued frame files + 40 pending files (560 non-record files > 512 LRU cap).
    device_id = "d_" + "b" * 32
    out_dir = store.ensure_peer_outbox_dir(device_id, root)
    for i in range(520):
        (out_dir / f"{i:013d}-1-{i:08x}.frame").write_text(
            json.dumps({"op": "net_epoch", "epoch": i}), encoding="utf-8"
        )
    store.ensure_pending_dir(root)
    template = types.PendingPairing(
        invite_id="tmpl",
        network_id=NETWORK,
        network_name="home-net",
        joiner_device_id="d_" + "c" * 32,
        joiner_name="joiner",
        sas="123456",
        fingerprint="fp",
        expires_at=time_now() + 600,
    )
    for i in range(40):
        body = template.to_json()
        body["invite_id"] = f"inv_m2_{i}"
        store.pending_path(f"inv_m2_{i}", root).write_text(json.dumps(body), encoding="utf-8")

    # Read them all through the real store loaders.
    assert len(store.queued_frames(device_id, root)) == 520
    for i in range(40):
        assert store.pending_pairing(f"inv_m2_{i}", root) is not None
    store.save_secrets(types.SecretState(network_id=NETWORK, epoch=1, secret="s"), root)
    assert store.load_secrets(NETWORK, root).secret == "s"

    assert set(pool) == {
        store._last_good_key(rec_path)
    }, f"last-good pool must contain ONLY the list_networks record key, got {len(pool)} keys"
    assert store._last_good_network(rec_path) is not None, "record last-good must not be evicted"

    # forget() clears the record's last-good entry immediately.
    store.forget(NETWORK, root)
    assert pool == {}
    assert store.list_networks(root) == []


def test_scandir_lock_never_resurrects_externally_deleted_network(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: externally unlinked B is excluded by stat even under scandir + read locks."""
    other_id = "n_ffffffffffffffffffffffff"
    store.save(_record(), root)
    store.save(_record(other_id, name="b-net"), root)
    other_root = root / "other"
    other_net_id = "n_eeeeeeeeeeeeeeeeeeeeeeee"
    store.save(_record(other_net_id, name="c-net"), other_root)

    assert len(store.list_networks(root)) == 2
    assert [r.network_id for r in store.list_networks(other_root)] == [other_net_id]

    # External unlink (another process's `lop network rm` bypasses this process's cache).
    store.record_path(other_id, root).unlink()

    real_scandir = os.scandir
    directory = store.networks_dir(root)
    other_dir = store.networks_dir(other_root)
    scandir_locked = True
    lock_both = False

    @contextmanager
    def fake_scandir(path: Any) -> Iterator[Any]:
        if scandir_locked and isinstance(path, (str, os.PathLike)):
            target_str = os.fspath(path)
            if target_str == os.fspath(directory) or (
                lock_both and target_str == os.fspath(other_dir)
            ):
                raise PermissionError(13, "Permission denied", target_str)
        with real_scandir(path) as it:
            yield list(it)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    # First: scandir locked, files on disk readable.
    listed = store.list_networks(root)
    assert [r.network_id for r in listed] == [NETWORK]

    # Second: also lock A's read_text so A is served from record last-good and B could
    # ONLY be excluded by the os.stat existence check (not by a fresh read of A).
    a_path = store.record_path(NETWORK, root)
    store._JSON_FILE_CACHE.clear()
    with monkeypatch.context() as sub:
        real_rt = Path.read_text

        def locked_a_read(self: Path, *a: Any, **k: Any) -> str:
            if self == a_path:
                raise PermissionError(13, "Permission denied", os.fspath(self))
            return real_rt(self, *a, **k)

        sub.setattr(Path, "read_text", locked_a_read)
        listed_locked = store.list_networks(root)
        assert [r.network_id for r in listed_locked] == [
            NETWORK
        ], "deleted B must never be resurrected from last-good under scandir lock"
    store._JSON_FILE_CACHE.clear()

    # Cross-root scoping preserved even with BOTH directories' scandir locked.
    lock_both = True
    assert [r.network_id for r in store.list_networks(other_root)] == [other_net_id]
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]
    lock_both = False

    # Recovery once scandir unlocks.
    scandir_locked = False
    assert [r.network_id for r in store.list_networks(root)] == [NETWORK]
    assert _corrupt_files(root) == []


def test_secrets_and_pending_loaders_never_use_last_good_on_corrupt_json(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 7: corrupt/tampered JSON never falls back to an earlier good value."""
    secret_hex = wire.b64u(b"q" * 32)
    store.save_secrets(types.SecretState(network_id=NETWORK, epoch=3, secret=secret_hex), root)
    secrets_file = store.secrets_path(NETWORK, root)
    assert store.load_secrets(NETWORK, root).secret == secret_hex
    store.save(_record(), root)
    assert len(store.list_networks(root)) == 1

    for bad in ('{"network_id": "x", broken', "[1, 2]"):
        secrets_file.write_text(bad, encoding="utf-8")
        store._JSON_FILE_CACHE.clear()
        with pytest.raises((OSError, ValueError, TypeError)) as load_err:
            store.load_secrets(NETWORK, root)
        assert getattr(load_err.value, "secret", None) != secret_hex
        with pytest.raises((OSError, ValueError, TypeError, types.MeshRefusal)) as req_err:
            store.require_secrets(NETWORK, root)
        assert secret_hex not in str(req_err.value)
    # Secrets file itself is never quarantined.
    assert not list(store.networks_dir(root).glob("*.secrets.json*.corrupt"))

    # Pending loaders on corrupt JSON return None, never an earlier parsed object.
    now = time_now()
    invite_id = "inv_corrupt_check"
    pre_id = "inv_corrupt_pre"
    pj_id = "join_corrupt_pj"
    ja_id = "ans_corrupt_ja"
    objects: list[tuple[Any, Any, Any, Any]] = [
        (
            store.save_pending_pairing,
            store.pending_pairing,
            store.pending_path,
            types.PendingPairing(
                invite_id=invite_id,
                network_id=NETWORK,
                network_name="n",
                joiner_device_id="d_" + "c" * 32,
                joiner_name="j",
                sas="1",
                fingerprint="f",
                expires_at=now + 600,
            ),
        ),
        (
            store.save_pair_decision,
            store.pair_decision,
            store.decision_path,
            types.PairDecision(invite_id=invite_id, decision="admit", matched=True),
        ),
        (
            store.save_pre_approval,
            lambda iid, r: store.pre_approval(iid, r, now=now + 10),
            store.pre_approval_path,
            types.PairPreApproval(
                invite_id=pre_id,
                network_id=NETWORK,
                joiner_device_id="d_" + "c" * 32,
                answered_by="",
                expires_at=now + 600,
            ),
        ),
        (
            store.save_pending_join,
            store.pending_join,
            store.parked_join_path,
            types.PendingJoin(
                invite_id=pj_id,
                network_id=NETWORK,
                network_name="n",
                inviter_device_id="d_" + "a" * 32,
                inviter_name="inv",
                sas="1",
                fingerprint="f",
                expires_at=now + 600,
            ),
        ),
        (
            store.save_join_answer,
            store.join_answer,
            store.join_answer_path,
            types.JoinAnswer(invite_id=ja_id, decision="admit", code="1"),
        ),
    ]
    for saver, loader, resolver, obj in objects:
        saver(obj, root)
        iid = obj.invite_id
        assert loader(iid, root) is not None, f"{obj} fixture failed to load valid object"
        target = resolver(iid, root)
        target.write_text('{"invite_id": "x", tampered', encoding="utf-8")
        store._JSON_FILE_CACHE.clear()
        assert loader(iid, root) is None, f"{iid} returned stale object on corrupt JSON"
        assert target.exists(), f"{iid} corrupt JSON must not be unlinked"

    pool = getattr(store, "_LAST_GOOD_JSON", {})
    for key in pool:
        assert ".pending.json" not in key and ".frame" not in key and ".secrets.json" not in key


def test_forget_removes_this_devices_own_copy_only(root: Path) -> None:
    record = _record()
    store.save(record, root)
    store.save_secrets(types.SecretState(network_id=NETWORK, epoch=1, secret="x"), root)
    removed = store.forget(NETWORK, root)
    assert len(removed) == 2
    assert not store.record_path(NETWORK, root).exists()
    assert not store.secrets_path(NETWORK, root).exists()


# ---------------------------------------------------------------------------
# Prune
# ---------------------------------------------------------------------------


def test_prune_drops_old_invites_but_never_a_burned_id(root: Path) -> None:
    record = _record()
    record.invites.append(
        types.InviteRecord(invite_id="old", minted_at=0.0, ttl_s=60.0, state="consumed")
    )
    record.invites.append(types.InviteRecord(invite_id="recent", minted_at=time_now(), ttl_s=600.0))
    record.members.append(
        types.MemberRecord(
            device_id="d_" + "b" * 32,
            removed_at=0.0,
            removed_by="d_" + "a" * 32,
            lifecycle="expired",
        )
    )
    record.removed_ids.append("d_" + "b" * 32)
    outcome = store.prune(record, now=time_now())
    assert [invite.invite_id for invite in record.invites] == ["recent"]
    assert outcome["tombstone_rows_dropped"] == 1
    # THE POINT: the row goes, the id stays, so the id cannot be re-admitted.
    assert record.removed_ids == ["d_" + "b" * 32]
    assert record.is_burned("d_" + "b" * 32)


def test_prune_keeps_a_recent_tombstone_row(root: Path) -> None:
    record = _record()
    record.members.append(
        types.MemberRecord(device_id="d_" + "b" * 32, removed_at=time_now(), lifecycle="expired")
    )
    outcome = store.prune(record, now=time_now())
    assert outcome["tombstone_rows_dropped"] == 0
    assert len(record.members) == 1


def time_now() -> float:
    import time

    return time.time()


# ---------------------------------------------------------------------------
# The durable outbox, and the convergence rule
# ---------------------------------------------------------------------------


def test_a_secret_is_never_queued_for_a_removed_recipient(root: Path) -> None:
    """CONVERGENCE RULE at the writer: a file is the one place a secret outlives the
    decision to stop trusting a device."""
    frame = {"op": "net_epoch", "epoch": 5, "secret": wire.b64u(b"s" * 32)}
    with pytest.raises(types.MeshRefusal) as excinfo:
        store.enqueue_frame("d_" + "b" * 32, frame, removed=True, root=root)
    assert excinfo.value.code == "removed_recipient"
    assert store.queued_frames("d_" + "b" * 32, root) == []
    # For an ACTIVE member the same frame is queued.
    store.enqueue_frame("d_" + "b" * 32, frame, removed=False, root=root)
    queued = store.queued_frames("d_" + "b" * 32, root)
    assert len(queued) == 1
    path, stored = queued[0]
    assert stored["secret"] == frame["secret"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_queued_frames_come_back_in_write_order_and_can_be_dropped(root: Path) -> None:
    for index in range(3):
        store.enqueue_frame(
            "d_" + "b" * 32,
            {"op": "net_epoch", "epoch": index},
            removed=False,
            root=root,
            now=100.0 + index,
        )
    queued = store.queued_frames("d_" + "b" * 32, root)
    assert [frame["epoch"] for _path, frame in queued] == [0, 1, 2]
    store.drop_frame(queued[0][0])
    assert len(store.queued_frames("d_" + "b" * 32, root)) == 2


def test_a_torn_queued_frame_does_not_block_the_queue(root: Path) -> None:
    store.enqueue_frame("d_" + "b" * 32, {"op": "net_epoch", "epoch": 1}, removed=False, root=root)
    torn = store.peer_outbox_dir("d_" + "b" * 32, root) / "0000000000000-1-aaaa.frame"
    torn.write_text("{torn", encoding="utf-8")
    assert len(store.queued_frames("d_" + "b" * 32, root)) == 1
    assert not torn.exists()


# ---------------------------------------------------------------------------
# The run/peers namespace (A2)
# ---------------------------------------------------------------------------


def _peer_record() -> types.PeerRecord:
    return types.PeerRecord(
        pid=os.getpid(),
        device_id="d_" + "a" * 32,
        device_name="laptop",
        instance_id="i_1",
        control_port=5123,
        control_key=wire.b64u(b"k" * 32),
        listen={"address": "127.0.0.1", "port": 4097, "advertised": []},
        networks=[{"network_id": NETWORK, "name": "home-net", "epoch": 1}],
    )


def test_a_peer_record_is_published_under_its_own_namespace(root: Path) -> None:
    """``lop sessions`` keeps meaning sessions: a relay record lives in a FOURTH
    namespace, so a session reader cannot mistake it for a session."""
    path = store.publish_peer_record(_peer_record(), root)
    assert path.parent.name == "peers"
    assert store.PEERS_RUN_DIRNAME not in ("", "run/mobile")
    assert types.PEERS_RUN_DIRNAME == "run/peers"
    scanned = store.scan_peer_records(root)
    assert len(scanned) == 1
    record, state = scanned[0]
    assert isinstance(record, types.PeerRecord)
    assert record.networks[0]["network_id"] == NETWORK
    store.unpublish_peer_record(os.getpid(), root)
    assert store.scan_peer_records(root) == []


def test_a_peer_record_carries_no_key_material(root: Path) -> None:
    """Stated as an assertion because the natural next change to this record is
    "add something helpful", and the helpful thing is always a key."""
    from local_operator.network import identity

    mine = identity.mint(root)
    record = _peer_record()
    record.device_id = mine.device_id
    payload = json.dumps(record.to_json())
    assert mine.private_key not in payload
    assert mine.public_key not in payload
    # The one key it MAY carry is the loopback control key, whose protection is the
    # 0600 file and the account — the same boundary a session record uses.
    assert record.control_key in payload


def test_peer_record_from_json_drops_unknown_keys() -> None:
    record = types.PeerRecord.from_json({"pid": 7, "heartbeat_at": 1.0, "future_field": "x"})
    assert record.pid == 7
    assert not hasattr(record, "future_field")


# ---------------------------------------------------------------------------
# Resolution by id, name, or not at all
# ---------------------------------------------------------------------------


def test_match_networks_prefers_the_id_then_the_name() -> None:
    first = _record("n_" + "1" * 24, name="home")
    second = _record("n_" + "2" * 24, name="home")
    third = _record("n_" + "3" * 24, name="lab")
    records = [first, second, third]
    assert store.match_networks(records, first.network_id) == [first]
    # Names are NOT unique by design, so an ambiguous name returns both and the
    # caller refuses rather than picking one.
    assert store.match_networks(records, "home") == [first, second]
    assert store.match_networks(records, "lab") == [third]
    assert store.match_networks(records, "missing") == []


# ---------------------------------------------------------------------------
# The invite sweep (2026-10-21: 24 dead "minted" rows on one record)
# ---------------------------------------------------------------------------

HOUR = 60 * 60.0


def test_prune_invites_drops_only_rows_dead_by_their_own_expiry_and_past_retention(
    root: Path,
) -> None:
    now = 2_000_000_000.0
    record = _record()
    record.invites = [
        # The measured shape: minted, 10-minute TTL, 400 hours ago. Dead.
        types.InviteRecord(invite_id="dead", minted_at=now - 400 * HOUR, ttl_s=600.0),
        # Expired but inside the retention window: kept for the audit of a recent try.
        types.InviteRecord(invite_id="recent", minted_at=now - 2 * HOUR, ttl_s=600.0),
        # A long-lived invite minted past the retention window but STILL redeemable:
        # the old minted_at-only rule would have deleted a live token.
        types.InviteRecord(invite_id="long", minted_at=now - 30 * HOUR, ttl_s=48 * HOUR),
        # Redeemed recently: its ceremony may still be finishing.
        types.InviteRecord(
            invite_id="redeemed",
            minted_at=now - 30 * HOUR,
            ttl_s=600.0,
            state="redeemed",
            redeemed_at=now - HOUR,
        ),
    ]
    dropped = store.prune_invites(record, now=now)
    assert [invite.invite_id for invite in dropped] == ["dead"]
    assert [invite.invite_id for invite in record.invites] == ["recent", "long", "redeemed"]


def test_sweep_invites_rewrites_only_records_it_changed_and_forgets_their_tokens(
    root: Path,
) -> None:
    now = 2_000_000_000.0
    dirty = _record()
    dirty.invites = [
        types.InviteRecord(invite_id="deadinvite", minted_at=now - 400 * HOUR, ttl_s=600.0),
        types.InviteRecord(invite_id="liveinvite", minted_at=now - 60.0, ttl_s=600.0),
    ]
    store.save(dirty, root)
    clean = _record(network_id="n_" + "f" * 24, name="clean")
    clean.invites = [types.InviteRecord(invite_id="fresh", minted_at=now - 60.0, ttl_s=600.0)]
    store.save(clean, root)
    store.save_invite_token("deadinvite", "tok-dead", root)
    store.save_invite_token("liveinvite", "tok-live", root)
    clean_sequence = store.load(clean.network_id, root).sequence

    assert store.sweep_invites(root, now=now) == 1
    assert [i.invite_id for i in store.load(NETWORK, root).invites] == ["liveinvite"]
    assert not store.invite_path("deadinvite", root).exists()
    assert store.invite_path("liveinvite", root).exists()
    # Nothing to drop means no write: the relay's own writers are not raced for nothing.
    assert store.load(clean.network_id, root).sequence == clean_sequence


def test_a_dead_minted_invite_lists_as_expired_without_changing_its_state() -> None:
    invite = types.InviteRecord(invite_id="x", minted_at=1000.0, ttl_s=600.0)
    assert invite.listed_state(1000.0 + 599) == "minted"
    assert invite.listed_state(1000.0 + 601) == "expired"
    assert invite.state == "minted"
    consumed = types.InviteRecord(invite_id="y", minted_at=1000.0, ttl_s=600.0, state="consumed")
    assert consumed.listed_state(1_000_000.0) == "consumed"
