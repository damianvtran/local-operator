"""The derived index: schema, search, filters, sorts, counts and metadata sync.

Every test here builds the index through :func:`indexer.rebuild_now` — the same
path the daemon takes — so a failure is a real projection/filter bug rather than
a fixture that assembled rows the writer would never produce.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.library import identity, indexer, service
from local_operator.library import store as store_module
from local_operator.library.metadata import MetadataStore
from local_operator.library.store import LibraryStore, fts_expression, search_tokens
from local_operator.session.attachments import cache_media

from ._fixtures import (
    OTHER,
    SESSION,
    config_root,
    image_rows,
    png,
    session,
    user_row,
    write_rows,
)

THIRD = "111111111111"
SECOND = "222222222222"


def _row(**fields: Any) -> dict[str, Any]:
    """One synthetic scan record, shaped like ``index._record_dict``."""
    base: dict[str, Any] = {
        "key": "",
        "path": None,
        "digest": None,
        "name": "",
        "kind": "other",
        "content_type": None,
        "size_bytes": None,
        "width": None,
        "height": None,
        "duration_s": None,
        "origin": "written",
        "tool": "write",
        "intent": None,
        "first_ts": 1.0,
        "last_ts": 1.0,
        "first_seq": 0,
        "last_seq": 0,
        "touches": 1,
        "highlighted": False,
        "title": "A session",
        "child_id": "",
        "label": None,
    }
    base.update(fields)
    return base


def seed(root: Path, *, rebuild: bool = True) -> None:
    first = root.parent / "quarterly-report.pdf"
    first.write_bytes(b"%PDF-1.4")
    second = root.parent / "notes.md"
    second.write_text("# notes")
    fourth = root.parent / "plans.txt"
    fourth.write_text("plans")
    block = cache_media(png(), "image/png", kind="image", name="cat.png")
    assert block and block.attachment
    session(
        root,
        SESSION,
        [
            user_row("u1", 1.0, "review the quarterly numbers"),
            *write_rows("w1", 2.0, first),
            *write_rows("w2", 3.0, second),
            *image_rows("g1", 4.0, block.attachment),
        ],
    )
    session(root, OTHER, [user_row("u2", 5.0, "look at the notes"), *write_rows("w3", 5.5, fourth)])
    if rebuild:
        indexer.rebuild_now(root)


def query(root: Path, **kwargs: Any) -> dict[str, Any]:
    return service.list_assets(root, service.Query(**kwargs))


def tear_root_page(store, table: str = "idx_occurrences") -> None:
    """Overwrite the root page of ``table`` with 0xff, for real.

    A root-page tear is the shape SQLite cannot DROP: the free-list walk needs
    the page header that no longer parses. Everything else in the file stays
    readable.
    """
    with store.read() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    # Explicitly closed: ``with sqlite3.connect(...)`` commits, it does NOT
    # close, and a leaked handle keeps the old inode (and its -shm) alive — a
    # later byte-copy substitution then answers "disk I/O error".
    raw = sqlite3.connect(store.path)
    try:
        page_size = int(raw.execute("PRAGMA page_size").fetchone()[0])
        root_page = int(
            raw.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        )
    finally:
        raw.close()
    with open(store.path, "r+b") as handle:
        handle.seek((root_page - 1) * page_size)
        handle.write(b"\xff" * page_size)


def stored_state(path: Path) -> dict[str, str]:
    """``idx_state`` straight from the file, bypassing the refusal guards."""
    raw = sqlite3.connect(path)
    try:
        return {
            str(key): str(value) for key, value in raw.execute("SELECT key, value FROM idx_state")
        }
    finally:
        raw.close()


def test_search_matches_prefixes_across_names_descriptions_tags_and_titles(
    tmp_path, monkeypatch
) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    metadata = MetadataStore(root)

    # A prefix of a name token, and nothing else: "report" is one token of
    # "quarterly-report.pdf" and appears in no conversation title here.
    assert query(root, q="eport")["total"] == 0, "search is token-prefix, not substring"
    assert query(root, q="report")["total"] == 1
    assert query(root, q="quarterly rep")["total"] == 1, "tokens are ANDed"
    # A user rename must not make the file unfindable by its filename.
    report_id = next(r["id"] for r in query(root)["rows"] if r["name"].endswith(".pdf"))
    service.update_asset(root, report_id, {"name": "Q3 Numbers"}, actor="user", source="user")
    assert query(root, q="q3")["total"] == 1
    assert query(root, q="report")["total"] == 1, "the filename must stay searchable"

    # Description.
    service.update_asset(
        root, report_id, {"description": "Revenue by region"}, actor="user", source="user"
    )
    assert query(root, q="reven")["total"] == 1

    # Tag name.
    tag = metadata.create_tag("finance")
    service.set_tags(root, report_id, [tag["id"]])
    assert query(root, q="financ")["total"] == 1
    service.set_tags(root, report_id, [])
    assert query(root, q="financ")["total"] == 0, "an untagged asset must leave the index"

    # Conversation title: every asset that occurred in OTHER is a match.
    assert query(root, q="look")["total"] == 1

    # Multiple tokens AND together.
    assert query(root, q="report plans")["total"] == 0, "tokens AND together"
    assert query(root, q="reporttypo")["total"] == 0


def test_a_query_with_no_token_matches_nothing(tmp_path, monkeypatch) -> None:
    """``!!`` is a query, not an absence of one: it must not answer all rows."""
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    assert query(root)["total"] == 4
    assert query(root, q="!!! ...")["total"] == 0
    # An EMPTY q is still "no filter".
    assert query(root, q="   ")["total"] == 4
    assert search_tokens("!!!") == []
    assert fts_expression("!!!") is None
    assert fts_expression("a b*c") == '"a"* AND "b"* AND "c"*'


def test_every_filter_and_combination(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    names = lambda frame: {row["name"] for row in frame["rows"]}  # noqa: E731
    everything = query(root)
    assert everything["total"] == 4

    assert names(query(root, categories=frozenset({"image"}))) == {"cat.png"}
    assert names(query(root, kinds=frozenset({"pdf"}))) == {"quarterly-report.pdf"}
    assert names(query(root, origin_groups=frozenset({"generated"}))) == {"cat.png"}
    assert names(query(root, origins=frozenset({"written"}))) == {
        "quarterly-report.pdf",
        "notes.md",
        "plans.txt",
    }
    assert names(query(root, highlighted=True)) == set()
    assert names(query(root, highlighted=False)) == names(everything)

    report_id = next(r["id"] for r in everything["rows"] if r["name"].endswith(".pdf"))
    metadata = MetadataStore(root)
    service.update_asset(root, report_id, {"favorite": True}, actor="user", source="user")
    assert names(query(root, favorite=True)) == {"quarterly-report.pdf"}
    service.update_asset(root, report_id, {"organized": True}, actor="user", source="user")
    assert names(query(root, organized=True)) == {"quarterly-report.pdf"}
    assert names(query(root, organized=False)) == names(everything) - {"quarterly-report.pdf"}

    tag = metadata.create_tag("finance")
    service.set_tags(root, report_id, [tag["id"]])
    assert names(query(root, tag=tag["id"])) == {"quarterly-report.pdf"}

    # Sessions: one id, and a comma list (EXISTS over occurrences).
    assert names(query(root, session=OTHER)) == {"plans.txt"}
    assert names(query(root, session_ids=frozenset({OTHER}))) == {"plans.txt"}
    assert names(query(root, session_ids=frozenset({SESSION, OTHER}))) == names(everything)

    # A combination narrows by AND, not by OR.
    combined = query(
        root,
        categories=frozenset({"image", "document"}),
        origin_groups=frozenset({"generated"}),
        q="cat",
    )
    assert names(combined) == {"cat.png"}

    final = query(root, scope="final")
    assert names(final) == {"cat.png"}, "only the generated artifact is 'kept' here"


def test_all_sorts_and_orders(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    for sort in service.SORTS:
        for order in (None, "asc", "desc"):
            frame = query(root, sort=sort, order=order, limit=50)
            assert len(frame["rows"]) == frame["total"], (sort, order)
            ids = [row["id"] for row in frame["rows"]]
            assert len(ids) == len(set(ids)), f"{sort}/{order} duplicated a row"

    names = [row["name"] for row in query(root, sort="name", order="asc")["rows"]]
    assert names == sorted(names, key=str.lower)
    names_desc = [row["name"] for row in query(root, sort="name", order="desc")["rows"]]
    assert names_desc == sorted(names, key=str.lower, reverse=True)

    recent = query(root, sort="recent")["rows"]
    stamps = [row["modified_at"] for row in recent]
    assert stamps == sorted(stamps, reverse=True), "recent is newest-first by default"
    oldest_first = [row["modified_at"] for row in query(root, sort="created", order="asc")["rows"]]
    assert oldest_first == sorted(oldest_first)


def test_counts_follow_insert_update_and_delete(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    all_counts = store.counts("all")
    assert all_counts["category"]["image"] == 1
    assert all_counts["origin_group"] == {"generated": 1, "created": 3}
    assert store.counts("final") == {
        "category": {"image": 1},
        "kind": {"image": 1},
        "origin_group": {"generated": 1},
    }

    path = root.parent / "extra.txt"
    path.write_text("x")
    key = identity.key_for(str(path), None)
    asset_id = identity.asset_id(key)
    with store.write() as connection:
        store.replace_session_occurrences(
            connection,
            THIRD,
            [_row(asset_id=asset_id, key=key, path=str(path), name="extra.txt")],
        )
        store.recompute_assets(connection, [asset_id])
    assert store.counts("all")["category"]["document"] == 4

    # An is_final transition moves a row BETWEEN scopes, both ways.
    with store.write() as connection:
        store.replace_session_occurrences(
            connection,
            THIRD,
            [
                _row(
                    asset_id=asset_id,
                    key=key,
                    path=str(path),
                    name="extra.txt",
                    highlighted=True,
                )
            ],
        )
        store.recompute_assets(connection, [asset_id])
    assert store.counts("final")["category"]["document"] == 1
    assert store.counts("all")["category"]["document"] == 4

    # Metadata favourite is an authoritative write, not a derived one: it must
    # not disturb the derived counts.
    metadata = MetadataStore(root)
    metadata.ensure_asset(asset_id, key, derived_name="extra.txt")
    metadata.update_fields(asset_id, {"favorite": True}, actor="user", source="user")
    assert store.counts("all")["category"]["document"] == 4

    with store.write() as connection:
        store.forget_session(connection, THIRD)
        store.recompute_assets(connection, [asset_id])
    assert store.counts("all")["category"]["document"] == 3
    assert store.counts("final")["category"] == {"image": 1}
    assert store.asset(asset_id) is None, "an asset with no occurrence is gone"


def test_deleting_a_session_removes_only_its_occurrences(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    before = {row["name"]: row for row in query(root)["rows"]}

    with store.write() as connection:
        affected = store.forget_session(connection, OTHER)
        store.recompute_assets(connection, affected)
    after = query(root)["rows"]
    assert len(after) == len(before) - 1
    assert "plans.txt" not in {row["name"] for row in after}
    assert "notes.md" in {row["name"] for row in after}, "another session still has it"
    assert store.counts("all")["origin_group"] == {"created": 2, "generated": 1}


def test_metadata_writes_reach_search_and_the_sorted_name_immediately(
    tmp_path, monkeypatch
) -> None:
    """Triggers, not a rebuild: a rename or a tag edit is visible on the next query."""
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    asset_id = row["id"]
    metadata = MetadataStore(root)
    store = LibraryStore(root)

    service.update_asset(root, asset_id, {"name": "Zebra Notes"}, actor="user", source="user")
    assert query(root, q="zebra")["total"] == 1
    assert query(root, q="zeb")["total"] == 1
    last = query(root, sort="name", order="asc")["rows"][-1]
    assert last["id"] == asset_id, "the rename moved the row to the end of a name sort"
    with store.read() as connection:
        stored = connection.execute(
            "SELECT effective_name FROM idx_assets WHERE asset_id = ?", (asset_id,)
        ).fetchone()
    assert stored["effective_name"] == "Zebra Notes"

    # A tag add, then a tag rename, then removal — each reaches the FTS row.
    tag = metadata.create_tag("invoice")
    service.set_tags(root, asset_id, [tag["id"]])
    assert query(root, q="invoic")["total"] == 1
    metadata.rename_tag(tag["id"], "receipts")
    assert query(root, q="invoic")["total"] == 0
    assert query(root, q="receip")["total"] == 1
    service.set_tags(root, asset_id, [])
    assert query(root, q="receip")["total"] == 0

    # A derived-only refresh must NOT overwrite a user name: recomputing an
    # asset used to fall back to its derived name and silently undo the rename.
    with store.write() as connection:
        store.recompute_assets(connection, [asset_id])
    assert query(root, q="zebra")["total"] == 1
    with store.read() as connection:
        stored = connection.execute(
            "SELECT effective_name, derived_name FROM idx_assets WHERE asset_id = ?", (asset_id,)
        ).fetchone()
    assert stored["effective_name"] == "Zebra Notes"
    assert stored["derived_name"] == "notes.md"


def test_the_index_is_rebuildable_and_survives_a_version_move(tmp_path, monkeypatch) -> None:
    """Every ``idx_*`` table is derived: dropping them costs a rebuild, never data."""
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept Name"}, actor="user", source="user")

    store = LibraryStore(root)
    with store.write() as connection:
        for table in (
            "idx_assets_fts",
            "idx_counts",
            "idx_occurrences",
            "idx_assets",
            "idx_sessions",
        ):
            connection.execute(f"DELETE FROM {table}")
        store.set_state(connection, backfill_done="0", revision="0")

    frame = query(root)
    assert frame["total"] == 0 and frame["state"] == "building"
    indexer.rebuild_now(root)
    frame = query(root)
    assert frame["total"] == 4
    assert next(r for r in frame["rows"] if r["id"] == row["id"])["name"] == "Kept Name"


def test_revision_advances_with_index_writes_and_metadata_edits(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    first = query(root)["revision"]
    path = root.parent / "later.txt"
    path.write_text("x")
    session(root, THIRD, write_rows("w9", 9, path))
    indexer.rebuild_now(root)
    second = query(root)["revision"]
    assert second > first

    row = query(root)["rows"][0]
    service.update_asset(root, row["id"], {"locked": True}, actor="user", source="user")
    assert query(root)["revision"] != second


def test_each_sort_keeps_its_default_direction(tmp_path, monkeypatch) -> None:
    """``order=None`` must mean ``DEFAULT_ORDER[sort]``, not "desc everywhere".

    The TUI and the mobile API leave ``order`` out. Reading ``query.order``
    alone turned ``sort=kind`` into a descending sort for every one of them.
    """
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    for sort, default in service.DEFAULT_ORDER.items():
        implicit, _ = store.query_page(service.Query(sort=sort), limit=50)
        explicit, _ = store.query_page(service.Query(sort=sort, order=default), limit=50)
        assert [asset.id for asset in implicit] == [asset.id for asset in explicit], sort


def test_the_schema_is_verified_once_per_process(tmp_path, monkeypatch) -> None:
    """A store per request must not re-run DDL on the read path.

    Proven with a CLOSED sqlite connection: once the process has verified the
    path, ``_ensure_schema`` answers True without issuing a single statement —
    if it tried any, the closed connection would raise. The control at the end
    is the same call on an unverified path, which must fail.
    """
    from local_operator.library.metadata import MetadataStore

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    for _ in range(3):
        query(root)

    dead = sqlite3.connect(":memory:")
    dead.close()
    assert LibraryStore(root)._ensure_schema(dead) is True
    assert MetadataStore(root)._ensure_schema(dead) is True

    # Negative control: an unverified path must reach SQL and fail.
    fresh = root.parent / "fresh-cfg"
    fresh.mkdir()
    from local_operator.library.store import IndexUnavailable

    with pytest.raises(IndexUnavailable):
        LibraryStore(fresh)._ensure_schema(dead)


def test_thumbnail_liveness_never_hashes_the_source(tmp_path, monkeypatch) -> None:
    """One stat per request, never a full-file read of the image."""
    import hashlib

    from local_operator.library.store import thumb_source_stamp

    # This store-only test owns the synthetic thumbnail row. Starting the real
    # indexer during listing lets its startup producer overwrite that same width.
    monkeypatch.setattr(service, "ensure_started", lambda _root: None)
    root = config_root(monkeypatch, tmp_path)
    image = root.parent / "photo.png"
    image.write_bytes(png())
    session(root, SESSION, write_rows("w1", 1.0, image))
    indexer.rebuild_now(root)
    asset_id = service.list_assets(root, service.Query())["rows"][0]["id"]
    store = LibraryStore(root)

    live = root.parent / "cached.webp"
    live.write_bytes(b"webp")
    with store.write() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO idx_thumbnails(asset_id, width, path, key, src, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (asset_id, 480, str(live), "0123456789abcdef-480", thumb_source_stamp(image), 1.0),
        )

    def boom(*args, **kwargs):
        raise AssertionError("liveness must not read the source bytes")

    monkeypatch.setattr(hashlib, "file_digest", boom)
    assert store.thumb_is_live(asset_id, 480) == live
    # A width with no row is a miss, decided without touching the source.
    assert store.thumb_is_live(asset_id, 240) is None


def test_two_widths_are_cached_and_served_separately(tmp_path, monkeypatch) -> None:
    """A single slot per asset could only serve the width generated last."""
    pytest.importorskip("PIL")
    # No background `library-thumbs` worker: its startup sweep generates the 480
    # width on its own schedule and races this explicit interleave (see
    # `_thumb_asset`). Without it the 480 write can collide mid-swap and
    # `ensure_thumbnail` returns None on CI shards.
    monkeypatch.setattr(service, "ensure_started", lambda _root: None)
    root = config_root(monkeypatch, tmp_path)
    image = root.parent / "photo.png"
    image.write_bytes(png())
    session(root, SESSION, write_rows("w1", 1.0, image))
    indexer.rebuild_now(root)
    asset_id = service.list_assets(root, service.Query())["rows"][0]["id"]
    store = LibraryStore(root)

    first = store.ensure_thumbnail(asset_id, width=240, quality=82)
    second = store.ensure_thumbnail(asset_id, width=480, quality=82)
    assert first and second and first != second
    assert first.endswith("-240.webp") and second.endswith("-480.webp")
    assert Path(first).is_file() and Path(second).is_file()

    # BOTH are served at their own width — the regression the review found.
    assert service.thumbnail(root, asset_id, 240).path == Path(first)
    assert service.thumbnail(root, asset_id, 480).path == Path(second)
    assert service.thumbnail(root, asset_id, 240).content_type == "image/webp"


def _thumb_asset(tmp_path, monkeypatch) -> tuple[Path, str, LibraryStore]:
    """One indexed PNG with NO background indexer, so a test owns every writer.

    ``list_assets`` would otherwise start the real ``library-thumbs`` worker,
    whose startup sweep generates the 480 width on its own schedule — the
    nondeterminism these tests replace with an explicit interleave.
    """
    pytest.importorskip("PIL")
    monkeypatch.setattr(service, "ensure_started", lambda _root: None)
    root = config_root(monkeypatch, tmp_path)
    image = root.parent / "photo.png"
    image.write_bytes(png())
    session(root, SESSION, write_rows("w1", 1.0, image))
    indexer.rebuild_now(root)
    asset_id = service.list_assets(root, service.Query())["rows"][0]["id"]
    return root, asset_id, LibraryStore(root)


def test_two_threads_writing_one_width_both_get_the_thumbnail(tmp_path, monkeypatch) -> None:
    """Two threads of ONE process share a pid, so a pid-only temp name collided.

    The flake: the test thread and the ``library-thumbs`` worker both wrote
    ``<key>.webp.<pid>.tmp``; the first ``os.replace`` consumed it and the
    second raised FileNotFoundError, which ``ensure_thumbnail`` swallowed into
    ``None``. The barrier forces that exact interleave: both writers have saved
    their temp before either replaces.
    """
    import threading

    root, asset_id, store = _thumb_asset(tmp_path, monkeypatch)
    barrier = threading.Barrier(2, timeout=10)
    real_replace = os.replace
    temps: list[str] = []

    def gated_replace(src, dst, *args, **kwargs):
        if str(dst).endswith(".webp"):
            temps.append(str(src))
            barrier.wait()
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(store_module.os, "replace", gated_replace)
    results: dict[str, str | None] = {}

    def generate(name: str) -> None:
        results[name] = LibraryStore(root).ensure_thumbnail(asset_id, width=480, quality=82)

    workers = [threading.Thread(target=generate, args=(name,)) for name in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=20)

    assert results["a"] and results["a"] == results["b"], results
    assert len(set(temps)) == 2, f"writers shared a temp file: {temps}"
    assert Path(results["a"]).is_file()
    assert store.thumb_is_live(asset_id, 480) == Path(results["a"])
    thumbs = root / "cache" / "library" / "thumbs"
    assert not list(thumbs.glob("*.tmp")), "a temp file leaked"


def test_a_peer_that_already_wrote_the_target_counts_as_success(tmp_path, monkeypatch) -> None:
    """A lost replace race over the SAME content key is not a failure.

    The target name is the source content hash plus the width, so a file a
    peer already put there is exactly the thumbnail this call was making.
    """
    root, asset_id, store = _thumb_asset(tmp_path, monkeypatch)
    real_replace = os.replace

    def peer_wins(src, dst, *args, **kwargs):
        if str(dst).endswith(".webp"):
            Path(dst).write_bytes(Path(src).read_bytes())
            Path(src).unlink()
            raise FileNotFoundError(src)
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(store_module.os, "replace", peer_wins)
    result = store.ensure_thumbnail(asset_id, width=480, quality=82)
    assert result and Path(result).is_file()
    assert store.thumb_is_live(asset_id, 480) == Path(result)


def test_a_failed_thumbnail_write_leaves_no_temp_file(tmp_path, monkeypatch) -> None:
    """A real failure still returns None, and never strands a ``.tmp`` in the cache."""
    root, asset_id, store = _thumb_asset(tmp_path, monkeypatch)
    real_replace = os.replace

    def disk_full(src, dst, *args, **kwargs):
        if str(dst).endswith(".webp"):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(store_module.os, "replace", disk_full)
    assert store.ensure_thumbnail(asset_id, width=480, quality=82) is None
    thumbs = root / "cache" / "library" / "thumbs"
    assert not list(thumbs.iterdir())
    assert store.thumb_is_live(asset_id, 480) is None


def test_a_decode_failure_never_records_a_stale_target(tmp_path, monkeypatch) -> None:
    """Only a lost REPLACE race may fall back to an existing target.

    The key is hashed before ``Image.open``; if the source is rewritten in
    between, decoding fails while a WebP for the OLD content already sits at
    the key. Recording that file under the new stamp would serve the old
    picture as the new one, so a decode failure must stay a failure.
    """
    root, asset_id, store = _thumb_asset(tmp_path, monkeypatch)
    # Precondition: the fixture must be a thumbnailable image whose source
    # exists, or the ``None`` below would pass for the wrong reason.
    thumb_source = store.thumbnail_source(asset_id)
    assert thumb_source is not None
    source, _content_type, _suffix = thumb_source
    assert source.is_file()
    real_key = store_module._thumb_key
    thumbs = root / "cache" / "library" / "thumbs"

    def key_then_rewrite(path, width):
        key = real_key(path, width)
        # A peer already published the old content's thumbnail ...
        sharded = thumbs / key[:2]
        sharded.mkdir(parents=True, exist_ok=True)
        (sharded / f"{key}.webp").write_bytes(b"old-content-webp")
        # ... and the source changes before this writer decodes it.
        Path(path).write_bytes(b"not an image any more")
        return key

    monkeypatch.setattr(store_module, "_thumb_key", key_then_rewrite)
    assert store.ensure_thumbnail(asset_id, width=480, quality=82) is None
    assert store.thumb_is_live(asset_id, 480) is None
    assert not list(thumbs.rglob("*.tmp"))


def test_a_path_token_is_searchable(tmp_path, monkeypatch) -> None:
    """``CameraRoll`` is a folder name: the old haystack matched the display path."""
    root = config_root(monkeypatch, tmp_path)
    folder = root.parent / "CameraRoll"
    folder.mkdir()
    photo = folder / "IMG_0001.png"
    photo.write_bytes(png())
    session(root, SESSION, write_rows("w1", 1.0, photo))
    indexer.rebuild_now(root)

    assert query(root, q="img")["total"] == 1
    assert query(root, q="camera")["total"] == 1
    assert query(root, q="cameraroll")["total"] == 1
    assert query(root, q="nothing")["total"] == 0


def test_name_sort_is_ascii_folded(tmp_path, monkeypatch) -> None:
    """Pins the documented limitation: ``COLLATE NOCASE`` folds A-Z only."""
    root = config_root(monkeypatch, tmp_path)
    rows: list[dict[str, Any]] = []
    for number, name in enumerate(("apple.txt", "Zebra.txt", "École.txt")):
        path = root.parent / name
        path.write_text("x")
        rows += write_rows(f"w{number}", float(number + 1), path)
    session(root, SESSION, rows)
    indexer.rebuild_now(root)

    ordered = [row["name"] for row in query(root, sort="name", order="asc", limit=10)["rows"]]
    assert ordered[0] == "apple.txt"
    assert ordered[1] == "Zebra.txt"
    # Byte order, not Unicode case folding: the accented name sorts last.
    assert ordered[-1] == "École.txt"


def test_a_schema_version_move_discards_the_index_and_its_state(tmp_path, monkeypatch) -> None:
    """A bump rebuilds the tables AND the counters, or the UI says ready on empty."""
    from local_operator.library.store import SCHEMA_VERSION

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    assert query(root)["state"] == "ready"

    # The lazy worker re-adds the readiness key from its own thread; stop it, or
    # this test races the very cache it is exercising.
    indexer.reset_for_tests()
    with store.write() as connection:
        connection.execute("UPDATE idx_state SET value = '99' WHERE key = 'schema_version'")
        connection.execute("UPDATE idx_state SET value = '2' WHERE key = 'sessions_total'")
    LibraryStore._ready_paths.discard(store._key)
    store.ensure_schema()

    # Read the STATE directly: a service call would start the indexer, which can
    # backfill this tiny config before the assertion runs.
    assert store.listing_state() == ("building", 0, 0)
    assert store.query_page(service.Query(), limit=10)[1] == 0
    assert store.state()["schema_version"] == str(SCHEMA_VERSION)
    assert store.state()["backfill_done"] == "0"

    # The version row is an upsert, so the NEXT start does not drop again: the
    # index the previous process built survives.
    indexer.rebuild_now(root)
    before = query(root)["total"]
    indexer.reset_for_tests()
    LibraryStore._ready_paths.discard(store._key)
    store.ensure_schema()
    assert query(root)["total"] == before


@pytest.mark.parametrize("missing_table", [False, True], ids=["empty-index", "missing-table"])
def test_recovery_drops_only_the_derived_tables(tmp_path, monkeypatch, missing_table) -> None:
    """A corrupt derived index rebuilds; names and tags are never lost."""
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept"}, actor="user", source="user")
    store = LibraryStore(root)
    tag = MetadataStore(root).create_tag("kept-by-tag")
    service.set_tags(root, row["id"], [tag["id"]])

    # The service read starts a writer. Join it before forcing damage and
    # inspect the empty projection through the store: another list request
    # would restart the writer and let it backfill while we check the reset.
    assert indexer.stop_started(indexer.ensure_started(root))
    with store.write() as connection:
        # Prove the projection exists and reflects the edit in the same
        # transaction that damages it. Recovery must handle both shapes.
        projected = connection.execute(
            "SELECT effective_name FROM idx_assets WHERE asset_id = ?", (row["id"],)
        ).fetchone()
        assert projected is not None and projected[0] == "Kept"
        if missing_table:
            connection.execute("DROP TABLE idx_assets")
        else:
            connection.execute("DELETE FROM idx_assets")
            connection.execute("DELETE FROM idx_counts")
    if not missing_table:
        assert store.query_page(service.Query())[1] == 0
    assert not indexer.is_running(root)

    assert store.recover_derived() is True
    assert store.state()["backfill_done"] == "0"
    indexer.rebuild_now(root)
    frame = query(root)
    assert frame["total"] == 4
    assert next(r for r in frame["rows"] if r["id"] == row["id"])["name"] == "Kept"
    assert frame["tags"] and frame["tags"][0]["name"] == "kept-by-tag"
    stored = MetadataStore(root).asset(row["id"])
    assert stored is not None and stored["name"] == "Kept"


def test_an_aggregate_does_not_depend_on_scan_order(tmp_path, monkeypatch) -> None:
    """Rescanning ONE session must not flip a shared asset's derived fields.

    Two sessions name the same file differently. The aggregate must be a
    function of the occurrence set ordered by TIME, not of which session was
    scanned last — under ``ORDER BY rowid`` the rescan moved its rows to the end
    and its record won.
    """
    root = config_root(monkeypatch, tmp_path)
    shared = root.parent / "shared.txt"
    shared.write_text("x")
    # The 1.0 session is indexed SECOND, so insertion order and time disagree.
    session(root, SECOND, write_rows("w2", 2.0, shared))
    session(root, OTHER, write_rows("w1", 1.0, shared))
    indexer.rebuild_now(root)
    asset_id = identity.asset_id(identity.key_for(str(shared), None))
    store = LibraryStore(root)
    before = store.asset(asset_id)
    assert before is not None

    # Re-insert the EARLIER session's rows with a DIFFERENT name: only its
    # rowid moves, its time does not.
    with store.write() as connection:
        store.forget_session(connection, OTHER)
        store.replace_session_occurrences(
            connection,
            OTHER,
            [
                {
                    "asset_id": asset_id,
                    "key": before.key,
                    "session_id": OTHER,
                    "title": "earlier",
                    "origin": "written",
                    "child_id": "",
                    "label": None,
                    "tool": "write",
                    "intent": None,
                    "first_ts": 1.0,
                    "last_ts": 1.0,
                    "first_seq": 1,
                    "last_seq": 1,
                    "touches": 1,
                    "highlighted": False,
                    "name": "from-the-earlier-session.txt",
                    "path": str(shared),
                    "kind": "text",
                    "content_type": "text/plain",
                    "size_bytes": 1,
                    "width": None,
                    "height": None,
                    "duration_s": None,
                }
            ],
        )
        store.recompute_assets(connection, [asset_id])
    after = store.asset(asset_id)
    assert after is not None
    # The 2.0 session is still the LAST in time, so it still names the asset.
    assert after.derived_name == "shared.txt"
    assert after.kind == before.kind


def test_recovery_rebuilds_a_malformed_derived_table(tmp_path, monkeypatch) -> None:
    """The case recovery exists for: a table that makes ``_ensure_schema`` fail.

    Reproduced on the round-1 head as a permanent 503 — ``recover_derived``
    opened through ``_connect``, whose schema step hit the same malformed table
    it was trying to drop.
    """
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    with store.write() as connection:
        connection.execute("DROP TABLE idx_assets")
        connection.execute("CREATE TABLE idx_assets(oops TEXT)")
        connection.execute("DROP TABLE idx_occurrences")
        connection.execute("CREATE TABLE idx_occurrences(oops TEXT)")
    LibraryStore._ready_paths.discard(store._key)

    assert store.recover_derived() is True
    frame = query(root)
    assert frame["total"] == 0
    indexer.rebuild_now(root)
    assert query(root)["total"] == 4


def test_an_empty_config_lists_as_ready(tmp_path, monkeypatch) -> None:
    """An empty journal directory is a finished empty index, not a build."""
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    store.ensure_schema()
    assert store.listing_state()[0] == "ready"

    # A session that exists but has not been indexed yet IS a build.
    session(root, SESSION, write_rows("w1", 1.0, root.parent / "a.txt"))
    assert store.listing_state()[0] == "building"


def test_concurrent_readers_survive_repeated_recovery(tmp_path, monkeypatch) -> None:
    """Six readers against 25 rebuilds: every call answers or raises 503-typed."""
    import threading

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    # The service starts a live worker on the first read; stop it so the only
    # writer in this test is the recoverer and the readers cannot be rescued by
    # a background reconcile that the assertion is not measuring.
    indexer.reset_for_tests()
    failures: list[BaseException] = []
    answered: list[int] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            try:
                service.list_assets(root, service.Query(scope="final"))
                answered.append(1)
            except service.LibraryUnavailable:
                answered.append(1)
            except BaseException as error:  # noqa: BLE001 - the point of the test
                failures.append(error)

    def recoverer() -> None:
        for _ in range(25):
            try:
                LibraryStore(root).recover_derived()
            except BaseException as error:  # noqa: BLE001
                failures.append(error)
            time.sleep(0.002)

    readers = [threading.Thread(target=reader) for _ in range(6)]
    for thread in readers:
        thread.start()
    recoverer()
    stop.set()
    for thread in readers:
        thread.join(10)

    assert not failures, failures[:1]
    assert answered, "the readers must have answered requests"
    # Discriminating: a recovery that lost the rows would leave the catalog
    # empty for good, so the rebuilt index must serve rows again.
    indexer.reset_for_tests()
    indexer.rebuild_now(root)
    assert query(root)["total"] == 4


def test_a_failed_derived_drop_rebuilds_the_database(tmp_path, monkeypatch) -> None:
    """QA Q-1: a torn b-tree cannot be DROPped, so the whole file is rebuilt.

    The authoritative tables live in their own btrees and stay readable, so the
    fallback copies them into a fresh database and swaps it in.
    """
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept"}, actor="user", source="user")
    tag = MetadataStore(root).create_tag("kept-by-tag")
    service.set_tags(root, row["id"], [tag["id"]])

    store = LibraryStore(root)

    def cannot_drop(self) -> None:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(LibraryStore, "_recreate_derived", cannot_drop)
    assert store.recover_derived() is True
    monkeypatch.undo()

    stored = MetadataStore(root).asset(row["id"])
    assert stored is not None and stored["name"] == "Kept"
    assert any(item["name"] == "kept-by-tag" for item in MetadataStore(root).asset_tags(row["id"]))
    assert store.state()["backfill_done"] == "0"
    indexer.rebuild_now(root)
    frame = query(root)
    renamed = next(r for r in frame["rows"] if r["id"] == row["id"])
    assert renamed["name"] == "Kept" and renamed["tags"][0]["name"] == "kept-by-tag"


def test_a_real_torn_root_page_recovers(tmp_path, monkeypatch) -> None:
    """The same case with real page damage, not a patched failure."""
    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept"}, actor="user", source="user")
    store = LibraryStore(root)

    # Fill idx_occurrences enough to own several pages, then checkpoint so the
    # damage lands in the main file rather than the WAL.
    with store.write() as connection:
        connection.executemany(
            "INSERT OR REPLACE INTO idx_occurrences(asset_id, session_id, title, origin, "
            "child_id, label, tool, intent, first_ts, last_ts, first_seq, last_seq, "
            "touches, highlighted) VALUES(?, ?, ?, 'generated', '', NULL, NULL, NULL, "
            "1.0, 1.0, NULL, NULL, 1, 0)",
            [(row["id"], f"{index:012x}", "x" * 400) for index in range(400)],
        )
    # Outside the write transaction: a checkpoint needs no open transaction.
    with store.read() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    tear_root_page(store)

    assert store.recover_derived() is True
    stored = MetadataStore(root).asset(row["id"])
    assert stored is not None and stored["name"] == "Kept"
    indexer.rebuild_now(root)
    assert query(root)["total"] >= 1


def test_two_concurrent_recoveries_swap_the_database_once(tmp_path, monkeypatch) -> None:
    """The process-wide lock must keep two requests from both rebuilding."""
    import threading

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    tear_root_page(store)

    swaps: list[int] = []
    original = LibraryStore._swap_in_database

    def counted(self, temp) -> None:
        swaps.append(1)
        original(self, temp)

    monkeypatch.setattr(LibraryStore, "_swap_in_database", counted)

    results: list[bool] = []

    def recover() -> None:
        results.append(LibraryStore(root).recover_derived())

    threads = [threading.Thread(target=recover) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert results == [True, True]
    assert sum(swaps) == 1, "the second reader must reuse the rebuilt file"
    indexer.reset_for_tests()
    indexer.rebuild_now(root)
    assert query(root)["total"] == 4


def test_a_busy_error_is_typed_but_not_corruption(tmp_path, monkeypatch) -> None:
    """A transient lock must not license throwing a healthy index away."""
    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    with pytest.raises(IndexUnavailable) as caught:
        with store.read():
            raise sqlite3.OperationalError("database is locked")
    assert caught.value.corrupt is False

    from local_operator.library import service

    monkeypatch.setattr(
        LibraryStore,
        "query_page",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(
            IndexUnavailable("database is locked", corrupt=False)
        ),
    )
    recovery_calls: list[int] = []
    monkeypatch.setattr(
        "local_operator.library.service._recover_index", lambda config: recovery_calls.append(1)
    )
    with pytest.raises(service.LibraryUnavailable):
        service.list_assets(root, service.Query())
    assert recovery_calls == []


def test_a_transient_io_error_is_retried_once_and_never_recovered(
    tmp_path, monkeypatch, caplog
) -> None:
    """A transient I/O error gets one fresh handle; persistent failure stays typed.

    The two connect/pragma catches used to raise ``IndexUnavailable`` with the
    default ``corrupt=True``, so a healthy index was rebuilt after an I/O
    hiccup. The retry is deliberately bounded to the transient codes: a
    corrupt file is neither retried nor mislabeled.
    """
    import logging

    from local_operator.library import service
    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    with store.read() as connection:
        row_id = connection.execute("SELECT asset_id FROM idx_assets LIMIT 1").fetchone()[0]
    real_connect = store_module.sqlite3.connect

    attempts: list[int] = []

    def transient_first(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            error = sqlite3.OperationalError("disk I/O error")
            error.sqlite_errorcode = 10
            raise error
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(store_module.sqlite3, "connect", transient_first)
    caplog.set_level(logging.WARNING, logger="local_operator.library.store")
    caplog.clear()
    with store.read() as connection:
        assert connection.execute("SELECT 1").fetchone()[0] == 1
    assert attempts == [1, 1], "one failure plus exactly one fresh handle"
    assert [
        record for record in caplog.records if record.name == "local_operator.library.store"
    ] == []

    recovery_calls: list[int] = []
    monkeypatch.setattr(
        "local_operator.library.service._recover_index",
        lambda config: recovery_calls.append(1),
    )
    attempts.clear()
    row = service.get_asset(root, row_id)
    assert row["id"] == row_id
    assert attempts[:2] == [1, 1], "the first connection failed once, then got a fresh handle"
    assert recovery_calls == []

    def persistent_failure(*args, **kwargs):
        attempts.append(1)
        error = sqlite3.OperationalError("disk I/O error")
        error.sqlite_errorcode = 10
        raise error

    monkeypatch.setattr(store_module.sqlite3, "connect", persistent_failure)
    before = len(attempts)
    with pytest.raises(IndexUnavailable) as caught:
        with LibraryStore(root).read():
            pass
    assert len(attempts) - before == 2, "exactly one retry, never a loop"
    assert caught.value.corrupt is False
    assert recovery_calls == []
    with pytest.raises(service.LibraryUnavailable):
        service.get_asset(root, row_id)
    assert recovery_calls == []

    def corrupt_failure(*args, **kwargs):
        attempts.append(1)
        error = sqlite3.DatabaseError("database disk image is malformed")
        error.sqlite_errorcode = 11
        raise error

    monkeypatch.setattr(store_module.sqlite3, "connect", corrupt_failure)
    before = len(attempts)
    with pytest.raises(IndexUnavailable) as caught:
        with LibraryStore(root).read():
            pass
    assert len(attempts) - before == 1, "damage is never retried"
    assert caught.value.corrupt is True
    with pytest.raises(service.LibraryUnavailable):
        service.get_asset(root, row_id)
    assert recovery_calls == [1], "only damage licenses the recovery"


def test_a_transient_pragma_error_closes_the_poisoned_handle_and_retries(
    tmp_path, monkeypatch
) -> None:
    """A pragma failure after open must close that handle before a fresh retry."""

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    real_connect = store_module.sqlite3.connect
    handles: list[Any] = []
    state = {"failed": False}

    class PragmaFailureConnection:
        def __init__(self, real) -> None:
            object.__setattr__(self, "_real", real)
            object.__setattr__(self, "closed", False)
            object.__setattr__(self, "queries", 0)

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __setattr__(self, name, value) -> None:
            if name in {"_real", "closed", "queries"}:
                object.__setattr__(self, name, value)
            else:
                setattr(self._real, name, value)

        def execute(self, sql, *args, **kwargs):
            if not state["failed"] and str(sql).lstrip().upper().startswith("PRAGMA BUSY_TIMEOUT"):
                state["failed"] = True
                error = sqlite3.OperationalError("disk I/O error")
                error.sqlite_errorcode = 10
                raise error
            object.__setattr__(self, "queries", self.queries + 1)
            return self._real.execute(sql, *args, **kwargs)

        def close(self):
            object.__setattr__(self, "closed", True)
            return self._real.close()

    def connect(*args, **kwargs):
        handle = PragmaFailureConnection(real_connect(*args, **kwargs))
        handles.append(handle)
        return handle

    monkeypatch.setattr(store_module.sqlite3, "connect", connect)
    with store.read() as connection:
        assert connection.execute("SELECT 1").fetchone()[0] == 1

    assert len(handles) == 2, "one failed handle plus exactly one fresh handle"
    first, second = handles
    assert first.closed is True, "the poisoned handle must be closed before retrying"
    assert second is not first, "the retry must use a fresh handle"
    assert second.closed is True
    assert second.queries > 0, "the fresh handle carries the successful read"


def test_a_torn_authoritative_table_refuses_rather_than_serving_empty(
    tmp_path, monkeypatch
) -> None:
    """R4-1: DDL never reads rows, so a torn ``assets`` passed the fast path."""
    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    store = LibraryStore(root)
    with store.read() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    page_size = int(sqlite3.connect(store.path).execute("PRAGMA page_size").fetchone()[0])
    with sqlite3.connect(store.path) as raw:
        root_page = int(
            raw.execute("SELECT rootpage FROM sqlite_master WHERE name = 'assets'").fetchone()[0]
        )
    with open(store.path, "r+b") as handle:
        handle.seek((root_page - 1) * page_size)
        handle.write(b"\xff" * page_size)

    # The metadata cannot be read, so no rebuild can preserve it: refuse.
    assert store.recover_derived() is False
    with pytest.raises(IndexUnavailable) as caught:
        with store.read() as connection:
            connection.execute("SELECT 1 FROM assets LIMIT 1").fetchone()
    assert caught.value.corrupt is True

    from local_operator.library import service

    with pytest.raises(service.LibraryUnavailable):
        service.list_assets(root, service.Query())


def test_an_extended_sqlite_result_code_is_classified_by_its_low_byte(tmp_path) -> None:
    """CPython reports extended codes (a constraint is 2067, not 19)."""
    from local_operator.library.store import _is_corruption

    corrupt = sqlite3.DatabaseError("database disk image is malformed")
    corrupt.sqlite_errorcode = 11 | (2 << 8)  # SQLITE_CORRUPT_VTAB-ish extended form
    assert _is_corruption(corrupt) is True

    constraint = sqlite3.DatabaseError("UNIQUE constraint failed")
    constraint.sqlite_errorcode = 2067  # SQLITE_CONSTRAINT_UNIQUE
    assert _is_corruption(constraint) is False


def test_a_crashed_rebuild_temp_file_is_collected(tmp_path, monkeypatch) -> None:
    from local_operator.library.store import DB_DIRNAME, DB_FILENAME

    root = config_root(monkeypatch, tmp_path)
    library = root / DB_DIRNAME
    library.mkdir(parents=True, exist_ok=True)
    stale = library / f"{DB_FILENAME}.rebuild-999999-1234"
    stale.write_bytes(b"left behind by a crash")
    live = library / f"{DB_FILENAME}.rebuild-{__import__('os').getpid()}-99"
    live.write_bytes(b"a rebuild may be alive on another thread")

    LibraryStore(root).ensure_schema()

    assert not stale.exists(), "another process's temp must be collected"
    assert live.exists(), "this process's in-flight temp must be left alone"


def test_an_unreadable_authoritative_table_refuses_after_a_restart(tmp_path, monkeypatch) -> None:
    """QA Q-R5-1: the refusal must survive the process, and heal when repaired.

    The first process refused correctly but had already dropped the derived
    tables; the NEXT one bootstrapped them empty, DDL never reads rows, and the
    app served 200/building with every asset 404. Nothing here starts the
    indexer: the question is what the STORE answers, and a background scan would
    only add timing noise.
    """
    import shutil

    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept"}, actor="user", source="user")
    indexer.reset_for_tests()
    store = LibraryStore(root)
    with store.read() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    backup = tmp_path / "before.db"
    shutil.copyfile(store.path, backup)
    tear_root_page(store, "assets")

    # Process A: refuses, and leaves the derived index alone.
    assert store.recover_derived() is False
    with pytest.raises(service.LibraryUnavailable):
        service.get_asset(root, row["id"])

    # Process B: every process-local cache is gone; the file is the same.
    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()
    restarted = LibraryStore(root)
    with pytest.raises(IndexUnavailable):
        with restarted.read():
            pass
    with pytest.raises(service.LibraryUnavailable):
        service.get_asset(root, row["id"])

    # Repair ONLY the torn page from the byte copy: the persisted flag must
    # clear and the catalog must serve again with its metadata intact.
    # An out-of-band repair happens with the app closed: drop this process's
    # held idle connection (process-local state, like ``_ready_paths``) before
    # deleting the WAL files it has mapped.
    store_module.release_keepers()
    for suffix in ("-wal", "-shm"):
        (root / "library" / f"library.sqlite3{suffix}").unlink(missing_ok=True)
    shutil.copyfile(backup, store.path)
    # The bytes predate the refusal, so the flag would be ABSENT — which never
    # exercises the clear branch (R6-2). Put it back: a repaired file carrying a
    # stale refusal is exactly the state the next launch must heal.
    with sqlite3.connect(store.path) as raw:
        raw.execute(
            "CREATE TABLE IF NOT EXISTS idx_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        raw.execute(
            "INSERT INTO idx_state(key, value) VALUES('recovery_failed', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = '1'"
        )
        raw.commit()
    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()

    healed = LibraryStore(root)
    # Cleared by a REAL recovery, which recreates the derived half.
    assert healed.state().get("recovery_failed") == "0"
    indexer.rebuild_now(root)
    frame = service.list_assets(root, service.Query())
    assert frame["state"] == "ready" and frame["total"] == 4
    kept = next(r for r in frame["rows"] if r["id"] == row["id"])
    assert kept["name"] == "Kept"


def test_a_healthy_empty_store_starts_ready(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    indexer.reset_for_tests()
    frame = service.list_assets(root, service.Query())
    assert frame["state"] == "ready" and frame["rows"] == [] and frame["total"] == 0


def test_a_deep_leaf_tear_keeps_refusing_across_a_restart(tmp_path, monkeypatch) -> None:
    """R6-1: a ``LIMIT 1`` probe cannot see a tear in a later leaf.

    The flag was cleared on that shallow evidence, and the next process served
    ``building`` with zero rows on a file the previous one had refused.
    """
    import shutil

    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    row = next(r for r in query(root)["rows"] if r["name"] == "notes.md")
    service.update_asset(root, row["id"], {"name": "Kept"}, actor="user", source="user")
    indexer.reset_for_tests()
    store = LibraryStore(root)

    # Enough authoritative rows for the assets b-tree to have many leaves.
    with store.write() as connection:
        connection.executemany(
            "INSERT OR REPLACE INTO assets(asset_id, key, name, name_source, "
            "description, description_source, favorite, locked, archived, "
            "created_at, updated_at) VALUES(?, ?, ?, ?, '', NULL, 0, 0, 0, 1.0, 1.0)",
            [(f"la_{index:016x}", f"key-{index}", f"n{index}", None) for index in range(3000)],
        )
    with store.read() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    backup = tmp_path / "before.db"
    shutil.copyfile(store.path, backup)

    raw = sqlite3.connect(store.path)
    try:
        page_size = int(raw.execute("PRAGMA page_size").fetchone()[0])
        root_page = int(
            raw.execute("SELECT rootpage FROM sqlite_master WHERE name = 'assets'").fetchone()[0]
        )
        leaves = [
            int(item[0])
            for item in raw.execute(
                "SELECT pageno FROM dbstat WHERE name = 'assets' AND pagetype = 'leaf' "
                "ORDER BY pageno DESC"
            )
        ]
    finally:
        raw.close()
    victim = next(page for page in leaves if page != root_page)
    with open(store.path, "r+b") as handle:
        handle.seek((victim - 1) * page_size)
        handle.write(b"\xff" * page_size)

    # The shallow probe still passes; only the integrity check sees the tear.
    assert store._probe_authoritative() is True
    assert store.recover_derived() is False
    assert stored_state(store.path).get("recovery_failed") == "1"

    # Restart: the flag must keep every read refused, not serve building/0.
    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()
    with pytest.raises(IndexUnavailable):
        with LibraryStore(root).read():
            pass
    with pytest.raises(service.LibraryUnavailable):
        service.get_asset(root, row["id"])

    # Repair the whole file from the pre-tear copy, carrying the stale flag.
    # An out-of-band repair happens with the app closed: drop this process's
    # held idle connection (process-local state, like ``_ready_paths``) before
    # deleting the WAL files it has mapped.
    store_module.release_keepers()
    for suffix in ("-wal", "-shm"):
        (root / "library" / f"library.sqlite3{suffix}").unlink(missing_ok=True)
    shutil.copyfile(backup, store.path)
    with sqlite3.connect(store.path) as raw:
        raw.execute(
            "INSERT INTO idx_state(key, value) VALUES('recovery_failed', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = '1'"
        )
        raw.commit()
    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()

    healed = LibraryStore(root)
    assert healed.state().get("recovery_failed") == "0"
    indexer.rebuild_now(root)
    frame = service.list_assets(root, service.Query())
    assert frame["state"] == "ready"
    kept = next(r for r in frame["rows"] if r["id"] == row["id"])
    assert kept["name"] == "Kept"


def test_a_derived_tear_with_a_failed_rebuild_keeps_refusing(tmp_path, monkeypatch) -> None:
    """A transient rebuild failure must not clear the flag and serve the tear."""
    from local_operator.library.store import IndexUnavailable

    root = config_root(monkeypatch, tmp_path)
    seed(root)
    indexer.reset_for_tests()
    store = LibraryStore(root)
    tear_root_page(store)

    original = LibraryStore._rebuild_database
    monkeypatch.setattr(LibraryStore, "_rebuild_database", lambda self: False)
    assert store.recover_derived() is False
    assert stored_state(store.path).get("recovery_failed") == "1"

    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()
    with pytest.raises(IndexUnavailable):
        with LibraryStore(root).read():
            pass

    # The disk frees; the next launch must succeed rather than trust the flag.
    monkeypatch.setattr(LibraryStore, "_rebuild_database", original)
    LibraryStore._ready_paths.clear()
    LibraryStore._failed_paths.clear()
    MetadataStore._ready_paths.clear()
    assert LibraryStore(root).state().get("recovery_failed") == "0"
    indexer.rebuild_now(root)
    assert query(root)["total"] == 4


def test_a_healed_file_reaches_ready_quickly_every_time(tmp_path, monkeypatch) -> None:
    """QA Q-1: a healed index reported `building` for up to 61 s.

    Recovery resets the denominator while the indexer may already have written
    it (or be parked on its next tick), so the wake is what turns "rows are all
    here" into `ready`. Ten independent heal rounds, each from a refused state.
    """
    for round_number in range(10):
        base = tmp_path / f"heal-{round_number}"
        base.mkdir()
        root = config_root(monkeypatch, base)
        asset = base / "kept.txt"
        asset.write_text("x")
        session(root, SESSION, write_rows("w1", 1.0, asset))
        indexer.rebuild_now(root)

        # A live worker, settled: this is the process that must NOT serve a
        # spinner while the catalog is complete.
        indexer.ensure_started(root)
        settled = service.list_assets(root, service.Query())
        assert settled["state"] == "ready" and settled["total"] == 1

        # A refusal persisted on a now-healthy file: the next process heals.
        raw = sqlite3.connect(LibraryStore(root).path)
        try:
            raw.execute(
                "INSERT INTO idx_state(key, value) VALUES('recovery_failed', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = '1'"
            )
            raw.commit()
        finally:
            raw.close()
        LibraryStore._ready_paths.clear()
        LibraryStore._failed_paths.clear()
        MetadataStore._ready_paths.clear()

        started = time.monotonic()
        frame = service.list_assets(root, service.Query())
        while time.monotonic() - started < 5.0:
            if frame["state"] == "ready" and frame["total"] == 1 and frame["rows"]:
                break
            time.sleep(0.02)
            frame = service.list_assets(root, service.Query())
        elapsed = time.monotonic() - started
        assert frame["state"] == "ready" and frame["total"] == 1, (
            f"round {round_number} stayed {frame['state']} with total "
            f"{frame['total']} after {elapsed:.2f}s"
        )
        assert elapsed < 5.0
        indexer.reset_for_tests()


def test_a_database_removed_under_the_process_is_migrated_before_the_next_read(
    tmp_path, monkeypatch
) -> None:
    """A config directory cleared under a live process must not read as damage.

    CI 40812326996: a leaked library worker reconciled a file whose derived
    schema was gone and logged ``IndexUnavailable: no such table: idx_sessions``
    with a traceback, which the i18n entrypoint test caught on stderr. The store
    caches "this PATH is migrated" per process, but readiness belongs to the
    FILE: ``sqlite3.connect`` happily CREATES an empty database at a path whose
    file was removed, and the cached verdict then skipped every CREATE. The
    first read answered with a missing-table error for an index that only needed
    its migration. The same path can outlive its file through a cache clear, a
    stale-tmp reaper, or a test removing its config root.
    """
    root = config_root(monkeypatch, tmp_path)
    asset = tmp_path / "kept.txt"
    asset.write_text("x")
    session(root, SESSION, write_rows("w1", 1.0, asset))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    assert LibraryStore(root).sessions(), "precondition: one indexed session"

    store.path.unlink()

    # Healing, not refusal: the rows are gone with the file (it was derived), so
    # an empty catalog is the honest answer, and the next scan refills it.
    assert LibraryStore(root).sessions() == {}
    with LibraryStore(root).read() as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"idx_sessions", "idx_state", "assets", "asset_tags"}.issubset(tables)

    # And the authoritative half came back too: the metadata store keys its own
    # readiness cache by the same path and would otherwise skip its DDL.
    assert MetadataStore(root).ensure_schema() is True
    assert indexer.rebuild_now(root) >= 1


def test_a_foreign_database_swapped_in_is_migrated_and_stays_readable(
    tmp_path, monkeypatch
) -> None:
    """The durable direction of R1-1: the replacement must not become "verified".

    A path-level check had an asymmetric failure the reviewer reproduced: if the
    DDL committed and the file was replaced before the verdict was recorded, the
    REPLACEMENT was recorded as migrated, so the bad state persisted for the life
    of the process — three consecutive reads failed. Asking the open handle makes
    the verdict belong to the file actually read, so this is one heal and three
    working reads. The replacement here is a real SQLite database with no library
    tables, i.e. the "database swapped in by another process" case.
    """
    root = config_root(monkeypatch, tmp_path)
    asset = tmp_path / "kept.txt"
    asset.write_text("x")
    session(root, SESSION, write_rows("w1", 1.0, asset))
    indexer.rebuild_now(root)
    store = LibraryStore(root)

    foreign = tmp_path / "foreign.sqlite3"
    raw = sqlite3.connect(foreign)
    try:
        raw.execute("CREATE TABLE unrelated(x)")
        raw.execute("INSERT INTO unrelated VALUES ('not a library table')")
        raw.commit()
    finally:
        raw.close()
    os.replace(foreign, store.path)

    # Not "one read heals": durability is what the finding was about.
    for attempt in range(3):
        assert LibraryStore(root).sessions() == {}, f"read {attempt + 1} did not heal"
    with LibraryStore(root).read() as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"idx_sessions", "idx_state", "assets", "tags"}.issubset(tables)


def test_a_metadata_first_read_on_a_replaced_file_does_not_raise(tmp_path, monkeypatch) -> None:
    """R1-2: the metadata store must not claim a readiness it did not establish.

    ``LibraryStore._connect`` used to be the only place a replaced file was
    noticed, so a metadata-first caller — the mobile tags route
    (``mobile/library.py``), ``desktop_librarian.py``, the ``library.service``
    asset operations — read a recreated empty file with the process-wide
    "verified" verdict still standing: ``ensure_schema()`` answered True without
    DDL and the first statement raised a bare ``no such table: tags``. The
    authoritative store now asks its own open handle, so it migrates that file
    and the read is empty rather than exceptional.
    """
    root = config_root(monkeypatch, tmp_path)
    assert MetadataStore(root).ensure_schema() is True
    LibraryStore(root).ensure_schema()
    LibraryStore(root).path.unlink()

    # Metadata-store-first, exactly the ordering the finding names.
    assert MetadataStore(root).ensure_schema() is True
    assert MetadataStore(root).list_tags() == []
    with MetadataStore(root)._read() as connection:  # noqa: SLF001 - the table is the claim
        assert connection is not None
        names = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"tags", "assets", "asset_tags"}.issubset(names)


def test_replacing_identical_occurrences_writes_nothing(tmp_path, monkeypatch) -> None:
    """Regression for the 2026-11-10 write churn: a no-op rescan is a no-op write.

    ``replace_session_occurrences`` returns only the assets whose rows changed
    and ``recompute_assets`` skips an unchanged aggregate, so the second,
    identical pass must leave ``total_changes`` where it was. A dropped row is
    still deleted and its asset recomputed (removed) — no stale data survives.
    """
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    store.ensure_schema()
    paths = [root.parent / f"doc{number}.txt" for number in range(3)]
    rows = []
    for number, path in enumerate(paths):
        path.write_text(str(number))
        key = identity.key_for(str(path), None)
        rows.append(
            _row(
                asset_id=identity.asset_id(key),
                key=key,
                path=str(path),
                name=path.name,
                size_bytes=1,
                first_ts=float(number),
                last_ts=float(number) + 0.5,
            )
        )
    with store.write() as connection:
        changed = store.replace_session_occurrences(connection, THIRD, rows)
        assert changed == {row["asset_id"] for row in rows}
        store.recompute_assets(connection, changed)

    with store.write() as connection:
        start = connection.total_changes
        assert store.replace_session_occurrences(connection, THIRD, list(rows)) == set()
        # Even asked to recompute everything, unchanged aggregates are not rewritten.
        store.recompute_assets(connection, [row["asset_id"] for row in rows])
        assert connection.total_changes == start

    # One row's content moved, one row disappeared: exactly those two assets change.
    moved = dict(rows[0], last_ts=9.0, touches=2)
    with store.write() as connection:
        changed = store.replace_session_occurrences(connection, THIRD, [moved, rows[1]])
        assert changed == {rows[0]["asset_id"], rows[2]["asset_id"]}
        store.recompute_assets(connection, changed)
    with store.read() as connection:
        assets = {
            str(row["asset_id"]): float(row["last_ts"])
            for row in connection.execute("SELECT asset_id, last_ts FROM idx_assets")
        }
        occurrences = connection.execute(
            "SELECT touches FROM idx_occurrences WHERE asset_id = ?", (rows[0]["asset_id"],)
        ).fetchall()
    assert assets == {rows[0]["asset_id"]: 9.0, rows[1]["asset_id"]: 1.5}
    assert [int(row["touches"]) for row in occurrences] == [2]


@pytest.mark.skipif(os.name == "nt", reason="no keeper on Windows (it would block the swap)")
def test_an_idle_keeper_keeps_the_wal_across_store_connections(tmp_path, monkeypatch) -> None:
    """Regression for the 2026-11-10 churn: closing the last connection is not free.

    Without a held connection every store call's close checkpointed and deleted
    the ``-wal`` and the next open rebuilt the ``-shm`` (~32 KiB written per
    open/close, ~85 opens/s in ``lop serve``). The keeper is what makes the
    ``-wal`` outlive a closed write; a replaced file gets a fresh keeper on the
    new inode instead of pinning the old one, and ``release_keepers`` lets go.
    """

    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    store.ensure_schema()
    with store.write() as connection:
        connection.execute(
            "INSERT INTO idx_state(key, value) VALUES('probe', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
        )
    database = store.path
    assert Path(f"{database}-wal").exists(), "the last close checkpointed and deleted the WAL"
    assert store_module._KEEPERS[str(database)][0] == database.stat().st_ino

    # An out-of-band replace (a recovery swap, a restore) moves the keeper.
    copy = database.with_name("copy.sqlite3")
    with store.read() as connection:
        connection.execute("VACUUM INTO ?", (str(copy),))
    # ``VACUUM INTO`` writes a rollback-journal file; the real swap's copy is
    # WAL like the live index, so match it.
    converted = sqlite3.connect(copy)
    converted.execute("PRAGMA journal_mode=WAL")
    converted.close()
    store_module.release_keepers(database)
    os.replace(copy, database)
    with store.read() as connection:
        assert connection.execute("SELECT value FROM idx_state WHERE key = 'probe'").fetchone()
    assert store_module._KEEPERS[str(database)][0] == database.stat().st_ino

    store_module.release_keepers()
    assert str(database) not in store_module._KEEPERS


def test_store_connections_keep_temp_structures_in_memory(tmp_path, monkeypatch) -> None:
    """Regression for the 2026-11-10 churn: statement journals must not hit disk.

    Each trigger-carrying write inside ``BEGIN IMMEDIATE`` opens a statement
    journal; with SQLite's default ``temp_store`` those were ``etilqs_*`` files
    and the biggest write source left in ``lop serve``. Both the index store and
    the metadata store share the file, so both must set it.
    """
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    store.ensure_schema()
    with store.read() as connection:
        assert connection.execute("PRAGMA temp_store").fetchone()[0] == 2
    metadata = MetadataStore(root)
    with metadata._connect() as connection:
        assert connection.execute("PRAGMA temp_store").fetchone()[0] == 2


def test_v3_to_v4_in_place_migration_preserves_index_and_backfills_columns(
    tmp_path, monkeypatch
) -> None:
    """Upgrading a v3 index to v4 runs in place without discarding rows or backfill_done."""
    root = config_root(monkeypatch, tmp_path)
    meta = MetadataStore(root)
    assert meta.ensure_schema() is True

    db_path = LibraryStore(root).path
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript("""
            CREATE TABLE idx_assets(
                asset_id TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL,
                path TEXT, digest TEXT, derived_name TEXT NOT NULL,
                effective_name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL, kind TEXT NOT NULL, content_type TEXT,
                origin TEXT NOT NULL, origin_group TEXT NOT NULL,
                origins TEXT NOT NULL, highlighted INTEGER NOT NULL DEFAULT 0,
                size_bytes INTEGER, width INTEGER, height INTEGER, duration_s REAL,
                first_ts REAL NOT NULL, last_ts REAL NOT NULL,
                is_final INTEGER NOT NULL DEFAULT 0,
                tag_names TEXT NOT NULL DEFAULT '',
                session_titles TEXT NOT NULL DEFAULT '',
                remote TEXT, remote_device TEXT, remote_device_name TEXT,
                indexed_at REAL NOT NULL);
            CREATE TABLE idx_occurrences(
                asset_id TEXT NOT NULL, key TEXT NOT NULL,
                session_id TEXT NOT NULL, title TEXT NOT NULL, origin TEXT NOT NULL,
                child_id TEXT, label TEXT, tool TEXT, intent TEXT,
                first_ts REAL NOT NULL, last_ts REAL NOT NULL,
                first_seq INTEGER NOT NULL, last_seq INTEGER NOT NULL,
                touches INTEGER NOT NULL, highlighted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(asset_id, session_id, origin));
            CREATE TABLE idx_sessions(
                session_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                sig_size INTEGER NOT NULL, sig_mtime REAL NOT NULL,
                sig_inode INTEGER NOT NULL, title_key TEXT NOT NULL,
                roster_key TEXT NOT NULL, revision REAL NOT NULL,
                complete INTEGER NOT NULL, indexed_at REAL NOT NULL,
                last_error TEXT, origin_device TEXT NOT NULL DEFAULT '',
                misses INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE idx_state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE idx_counts(
                scope TEXT NOT NULL, bucket TEXT NOT NULL, value TEXT NOT NULL,
                n INTEGER NOT NULL, PRIMARY KEY(scope, bucket, value));
            CREATE TABLE idx_thumbnails(
                asset_id TEXT NOT NULL, width INTEGER NOT NULL,
                path TEXT NOT NULL, key TEXT NOT NULL,
                src TEXT NOT NULL, created_at REAL NOT NULL,
                PRIMARY KEY(asset_id, width));
            CREATE VIRTUAL TABLE idx_assets_fts USING fts5(
                name, description, tags, sessions, path,
                tokenize='unicode61 remove_diacritics 2');
            CREATE INDEX idx_occurrences_asset ON idx_occurrences(asset_id);
            CREATE INDEX idx_thumbnails_asset ON idx_thumbnails(asset_id);
            """)
        aid = "la_0011223344556677"
        conn.execute(
            "INSERT INTO assets(asset_id, key, name, name_source, favorite, "
            "organized_at, created_at, updated_at) "
            "VALUES(?, 'p:/tmp/spec.md', 'Spec', 'librarian', 1, 555.0, 1.0, 2.0)",
            (aid,),
        )
        conn.execute(
            "INSERT INTO idx_assets(asset_id, key, path, derived_name, effective_name, "
            "category, kind, origin, origin_group, origins, first_ts, last_ts, "
            "is_final, indexed_at) VALUES(?, 'p:/tmp/spec.md', '/tmp/spec.md', "
            "'spec.md', 'Spec', 'document', 'markdown', 'generated', 'created', "
            '\'["generated","edited"]\', 10.0, 30.0, 1, 30.0)',
            (aid,),
        )
        for idx, sid in enumerate(("s1", "s2", "s3"), start=1):
            conn.execute(
                "INSERT INTO idx_occurrences(asset_id, key, session_id, title, origin, "
                "first_ts, last_ts, first_seq, last_seq, touches) "
                "VALUES(?, 'p:/tmp/spec.md', ?, ?, 'generated', ?, ?, 1, 1, 1)",
                (aid, sid, f"Session {idx}", float(idx * 10), float(idx * 10)),
            )
        conn.execute("INSERT INTO idx_state(key, value) VALUES('schema_version', '3')")
        conn.execute("INSERT INTO idx_state(key, value) VALUES('backfill_done', '1')")
        conn.execute("INSERT INTO idx_state(key, value) VALUES('revision', '7')")
        conn.execute(
            "INSERT INTO idx_counts(scope, bucket, value, n) "
            "VALUES('all', 'category', 'document', 1), ('final', 'category', 'document', 1)"
        )
        conn.commit()
    finally:
        conn.close()

    store = LibraryStore(root)
    assert store.ensure_schema() is True
    assert store.state()["schema_version"] == "4"
    assert store.state()["backfill_done"] == "1"
    assert store.state()["revision"] == "7"

    with store.read() as read_conn:
        row = read_conn.execute(
            "SELECT origins_mask, favorite, organized_at, session_count "
            "FROM idx_assets WHERE asset_id = ?",
            (aid,),
        ).fetchone()
        assert row is not None
        expected_mask = store_module.origins_to_mask(("generated", "edited"))
        assert row["origins_mask"] == expected_mask
        assert row["favorite"] == 1
        assert row["organized_at"] == 555.0
        assert row["session_count"] == 3
        indexes = {
            r[0] for r in read_conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert "idx_occurrences_asset" not in indexes
        assert "idx_thumbnails_asset" not in indexes
        assert "idx_assets_final_recent" in indexes
        tables = {
            r[0] for r in read_conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert "idx_previews" in tables

    # Metadata triggers mirror subsequent favorite/organized_at mutations onto idx_assets.
    meta.update_fields(aid, {"favorite": False}, actor="user", at=600.0)
    with store.read() as read_conn:
        fav = read_conn.execute(
            "SELECT favorite FROM idx_assets WHERE asset_id = ?", (aid,)
        ).fetchone()
        assert fav is not None and fav[0] == 0


def test_list_bundle_uses_one_connection_and_caps_listing_occurrences(
    tmp_path, monkeypatch
) -> None:
    """Listing opens one connection, caps occurrences to 5, and keeps exact session_count."""
    root = config_root(monkeypatch, tmp_path)
    shared = tmp_path / "shared.md"
    shared.write_text("# Shared doc\n", encoding="utf-8")
    for idx in range(10):
        sid = f"{idx:012x}"
        session(root, sid, write_rows(f"w{idx}", float(idx + 1), shared))
    indexer.rebuild_now(root)
    store = LibraryStore(root)

    opens = 0
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_connect(*args, **kwargs)

    # Warm keeper + schema first, then measure a live listing bundle.
    q = service.Query(scope="all", limit=20)
    store.list_bundle(q, limit=20)
    monkeypatch.setattr(sqlite3, "connect", counting_connect)
    bundle = store.list_bundle(q, limit=20, occurrence_cap=5)
    assert opens == 1
    assert len(bundle.assets) == 1
    listed = bundle.assets[0]
    assert len(listed.occurrences) == 5
    assert listed.session_count == 10
    assert listed.first_ts == pytest.approx(1.5)
    assert listed.last_ts == pytest.approx(10.5)
    # Most recent 5 sessions are returned.
    assert [occ.session_id for occ in listed.occurrences] == [f"{i:012x}" for i in range(9, 4, -1)]

    # Detail bundle retains full occurrence history (up to detail cap).
    detail = store.asset_detail_bundle(listed.id, occurrence_cap=200)
    assert detail is not None
    assert len(detail.asset.occurrences) == 10
    assert detail.asset.session_count == 10


def test_origins_mask_query_plan_librarian_counts_and_batched_primary_tags(
    tmp_path, monkeypatch
) -> None:
    """Origin filters avoid json_each, librarian_counts is exact, primary_tags batches."""
    root = config_root(monkeypatch, tmp_path)
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha", encoding="utf-8")
    b.write_text("beta", encoding="utf-8")
    session(root, SESSION, write_rows("w1", 1.0, a) + write_rows("w2", 2.0, b))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    meta = MetadataStore(root)

    with store.read() as conn:
        ids = [r[0] for r in conn.execute("SELECT asset_id FROM idx_assets ORDER BY last_ts")]
    assert len(ids) == 2

    # Organize one of two assets and assign primary tags to both.
    tag = meta.create_tag("project-x")
    meta.ensure_asset(ids[0], f"p:{a}", derived_name="a.txt")
    meta.ensure_asset(ids[1], f"p:{b}", derived_name="b.txt")
    meta.update_fields(
        ids[0], {"name": "Organized A", "organized_at": 10.0}, actor="librarian", at=10.0
    )
    meta.set_asset_tags(ids[0], [tag["id"]], primary=tag["id"], actor="user")
    meta.set_asset_tags(ids[1], [tag["id"]], primary=tag["id"], actor="user")

    counts = store.librarian_counts()
    assert counts["total"] == 2
    assert counts["unorganized"] == 1
    assert counts["state"] == "ready"

    primaries = meta.primary_tags(ids)
    assert primaries == {ids[0]: tag["id"], ids[1]: tag["id"]}

    # Verify origins filter uses origins_mask bitmask and never touches json_each.
    origin_q = service.Query(scope="all", origins=frozenset({"written"}), limit=10)
    where_parts, params = store_module._where_clause(origin_q)
    where_sql = " AND ".join(where_parts)
    assert "origins_mask" in where_sql
    assert "json_each" not in where_sql
    with store.read() as conn:
        plan = "\n".join(
            str(r[3])
            for r in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT i.asset_id FROM idx_assets i WHERE {where_sql}",
                params,
            )
        )
    assert "json_each" not in plan.lower()
    assets, total = store.query_page(origin_q, limit=10)
    assert total == 2
    assert len(assets) == 2


def test_sharded_thumbnails_backwards_compat_and_orphan_prune(tmp_path, monkeypatch) -> None:
    """New thumbs write into <key[:2]>/<key>.webp, flat cache still resolves, orphans prune."""
    root, asset_id, store = _thumb_asset(tmp_path, monkeypatch)
    thumbs = root / "cache" / "library" / "thumbs"
    key = store.ensure_thumbnail(asset_id, width=480, quality=82)
    assert key is not None
    built = store.thumb_is_live(asset_id, 480)
    assert built is not None and built.is_file()
    assert built.parent.parent == thumbs
    assert len(built.parent.name) == 2

    # Freshly created orphan WebP (< grace_s) must survive so in-flight writes
    # published before INSERT INTO idx_thumbnails are never deleted mid-flight.
    orphan_dir = thumbs / "ff"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    orphan = orphan_dir / "ffdeadbeef000000.webp"
    orphan.write_bytes(b"stale")
    assert store.prune_orphan_thumbnails(grace_s=60.0) == 0
    assert orphan.is_file()

    # Symlinked shard directories or leaf files pointing outside thumbs/ must
    # NEVER be traversed or unlinked, even when aged past grace_s.
    outside = tmp_path / "outside_precious"
    outside.mkdir()
    precious = outside / "precious.txt"
    precious.write_text("keep me", encoding="utf-8")
    old_mtime = time.time() - 3600.0
    os.utime(precious, (old_mtime, old_mtime))
    os.utime(orphan, (old_mtime, old_mtime))
    sym_dir = thumbs / "ee"
    sym_dir.symlink_to(outside)
    sym_file = orphan_dir / "link.webp"
    sym_file.symlink_to(precious)

    removed = store.prune_orphan_thumbnails(grace_s=60.0)
    assert removed == 1
    assert not orphan.exists()
    assert built.is_file()
    assert precious.is_file(), "prune_orphan_thumbnails followed a symlink outside thumbs/"

    # Backwards-compat: a legacy flat <key>.webp file still resolves via thumb_is_live.
    flat = thumbs / built.name
    built.rename(flat)
    resolved = store.thumb_is_live(asset_id, 480)
    assert resolved == flat


def test_v3_to_v4_migration_busy_and_already_migrated_never_drop_derived(
    tmp_path, monkeypatch
) -> None:
    """Lock contention or peer-completed migration must never fall back to _drop_derived."""
    root = config_root(monkeypatch, tmp_path)
    meta = MetadataStore(root)
    assert meta.ensure_schema() is True
    db_path = LibraryStore(root).path

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
            CREATE TABLE idx_assets(
                asset_id TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL,
                path TEXT, digest TEXT, derived_name TEXT NOT NULL,
                effective_name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL, kind TEXT NOT NULL, content_type TEXT,
                origin TEXT NOT NULL, origin_group TEXT NOT NULL,
                origins TEXT NOT NULL, highlighted INTEGER NOT NULL DEFAULT 0,
                size_bytes INTEGER, width INTEGER, height INTEGER, duration_s REAL,
                first_ts REAL NOT NULL, last_ts REAL NOT NULL,
                is_final INTEGER NOT NULL DEFAULT 0,
                tag_names TEXT NOT NULL DEFAULT '',
                session_titles TEXT NOT NULL DEFAULT '',
                remote TEXT, remote_device TEXT, remote_device_name TEXT,
                indexed_at REAL NOT NULL);
            CREATE TABLE idx_occurrences(
                asset_id TEXT NOT NULL, key TEXT NOT NULL,
                session_id TEXT NOT NULL, title TEXT NOT NULL, origin TEXT NOT NULL,
                child_id TEXT, label TEXT, tool TEXT, intent TEXT,
                first_ts REAL NOT NULL, last_ts REAL NOT NULL,
                first_seq INTEGER NOT NULL, last_seq INTEGER NOT NULL,
                touches INTEGER NOT NULL, highlighted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(asset_id, session_id, origin));
            CREATE TABLE idx_sessions(
                session_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                sig_size INTEGER NOT NULL, sig_mtime REAL NOT NULL,
                sig_inode INTEGER NOT NULL, title_key TEXT NOT NULL,
                roster_key TEXT NOT NULL, revision REAL NOT NULL,
                complete INTEGER NOT NULL, indexed_at REAL NOT NULL,
                last_error TEXT, origin_device TEXT NOT NULL DEFAULT '',
                misses INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE idx_state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE idx_counts(
                scope TEXT NOT NULL, bucket TEXT NOT NULL, value TEXT NOT NULL,
                n INTEGER NOT NULL, PRIMARY KEY(scope, bucket, value));
            CREATE TABLE idx_thumbnails(
                asset_id TEXT NOT NULL, width INTEGER NOT NULL,
                path TEXT NOT NULL, key TEXT NOT NULL,
                src TEXT NOT NULL, created_at REAL NOT NULL,
                PRIMARY KEY(asset_id, width));
            CREATE VIRTUAL TABLE idx_assets_fts USING fts5(
                name, description, tags, sessions, path,
                tokenize='unicode61 remove_diacritics 2');
            """)
        aid = "la_aaaaaaaaaaaaaaaa"
        conn.execute(
            "INSERT INTO idx_assets(asset_id, key, path, derived_name, effective_name, "
            "category, kind, origin, origin_group, origins, first_ts, last_ts, "
            "is_final, indexed_at) VALUES(?, 'p:/tmp/keep.md', '/tmp/keep.md', "
            "'keep.md', 'keep.md', 'document', 'markdown', 'written', 'created', "
            "'[\"written\"]', 1.0, 2.0, 1, 2.0)",
            (aid,),
        )
        conn.execute("INSERT INTO idx_state(key, value) VALUES('schema_version', '3')")
        conn.execute("INSERT INTO idx_state(key, value) VALUES('backfill_done', '1')")
        conn.commit()
    finally:
        conn.close()

    drop_calls: list[int] = []
    real_drop = LibraryStore._drop_derived

    def spy_drop(connection):
        drop_calls.append(1)
        return real_drop(connection)

    monkeypatch.setattr(LibraryStore, "_drop_derived", staticmethod(spy_drop))

    # Case A: Peer holds BEGIN IMMEDIATE (simulating ongoing v3 -> v4 migration).
    holder = sqlite3.connect(db_path, timeout=0.1, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        peer_conn = sqlite3.connect(db_path, timeout=0.05, isolation_level=None)
        try:
            peer_conn.execute("PRAGMA busy_timeout=50")
            with pytest.raises(store_module.IndexUnavailable) as exc_info:
                LibraryStore._migrate_v3_to_v4(peer_conn)
            assert exc_info.value.corrupt is False
        finally:
            peer_conn.close()
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert drop_calls == []

    # Now let the real v3 -> v4 migration succeed cleanly.
    store = LibraryStore(root)
    assert store.ensure_schema() is True
    assert drop_calls == []
    assert store.state()["schema_version"] == "4"
    assert store.state()["backfill_done"] == "1"

    # Case B: Re-entering _migrate_v3_to_v4 after a peer already migrated to v4
    # returns True cleanly without touching rows or calling _drop_derived.
    with store.read() as read_conn:
        assert LibraryStore._migrate_v3_to_v4(read_conn) is True
        count = read_conn.execute("SELECT COUNT(*) FROM idx_assets").fetchone()[0]
    assert count == 1
    assert drop_calls == []


def test_preview_candidates_refreshes_modified_files_and_ooxml_magic_sniff(
    tmp_path, monkeypatch
) -> None:
    """Explicit asset_ids refresh modified previews, and raw OOXML fallback sniffs magic."""
    root = config_root(monkeypatch, tmp_path)
    note = tmp_path / "live.md"
    note.write_text("# Version One\n\nInitial copy.\n", encoding="utf-8")
    session(root, SESSION, write_rows("w1", 1.0, note))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    with store.read() as conn:
        asset_id = conn.execute("SELECT asset_id FROM idx_assets").fetchone()[0]

    assert store.ensure_preview(asset_id) is True
    # Startup sweep (asset_ids=None) skips already-populated rows ...
    assert asset_id not in store.preview_candidates(limit=50)
    # ... while explicit dirty asset_ids still include it so edits refresh.
    assert asset_id in store.preview_candidates(asset_ids=[asset_id], limit=50)

    # Modify the file on disk (different size/mtime) and verify ensure_preview updates it.
    note.write_text("# Version Two\n\nUpdated body text with more words.\n", encoding="utf-8")
    assert store.ensure_preview(asset_id) is True
    with store.read() as conn:
        snippet = conn.execute(
            "SELECT snippet FROM idx_previews WHERE asset_id = ?", (asset_id,)
        ).fetchone()[0]
    assert "Version Two" in snippet

    # Pillow-absent fallback in save_ooxml_thumbnail refuses non-image bytes and accepts PNG.
    monkeypatch.setattr(store_module, "_image_module", lambda: None)
    assert store.save_ooxml_thumbnail(asset_id, b"<html>not an image</html>", ".jpg", "s1") is None
    saved = store.save_ooxml_thumbnail(asset_id, png(), ".jpg", "s1")
    assert saved is not None and saved.endswith(".png")


def test_library_store_enables_incremental_auto_vacuum_and_maintains_freelist(
    tmp_path, monkeypatch
) -> None:
    """New library.sqlite3 enables auto_vacuum=INCREMENTAL and maintain_vacuum reclaims pages."""
    import shutil
    from collections import namedtuple

    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    assert store.ensure_schema() is True

    with store.read() as conn:
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2

    # Populate and delete rows to create freelist pages, then run incremental_vacuum.
    with store.write() as conn:
        conn.executemany(
            "INSERT INTO idx_state(key, value) VALUES(?, ?)",
            [(f"tmp_k_{i}", "x" * 2048) for i in range(200)],
        )
    with store.write() as conn:
        conn.execute("DELETE FROM idx_state WHERE key LIKE 'tmp_k_%'")
    with store.read() as conn:
        fl_before = conn.execute("PRAGMA freelist_count").fetchone()[0]
    assert fl_before > 0

    assert store.maintain_vacuum() == "incremental_vacuum"
    with store.read() as conn:
        fl_after = conn.execute("PRAGMA freelist_count").fetchone()[0]
    assert fl_after == 0

    # Legacy DB (auto_vacuum=0) converts once via headroom-guarded VACUUM when over threshold.
    legacy_root = tmp_path / "legacy_cfg"
    legacy_root.mkdir()
    legacy_db = legacy_root / "library" / "library.sqlite3"
    legacy_db.parent.mkdir(parents=True)
    raw = sqlite3.connect(legacy_db)
    raw.execute("PRAGMA auto_vacuum=NONE")
    raw.execute("CREATE TABLE seed_blob(id INTEGER PRIMARY KEY, body TEXT)")
    raw.executemany("INSERT INTO seed_blob(body) VALUES(?)", [("y" * 2048,) for _ in range(120)])
    raw.commit()
    raw.execute("DELETE FROM seed_blob")
    raw.commit()
    raw.close()

    legacy_store = LibraryStore(legacy_root)
    assert legacy_store.ensure_schema() is True
    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(10**9, 999_000_000, 1_000_000))
    assert (
        legacy_store.maintain_vacuum(
            full_vacuum_min_freelist_bytes=1, full_vacuum_min_freelist_ratio=0.01
        )
        == "skipped_low_disk"
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(10**11, 10**9, 10 * 1024**3))
    assert (
        legacy_store.maintain_vacuum(
            full_vacuum_min_freelist_bytes=1, full_vacuum_min_freelist_ratio=0.01
        )
        == "vacuum"
    )
    with legacy_store.read() as conn:
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
        assert conn.execute("PRAGMA freelist_count").fetchone()[0] == 0


def test_maintain_vacuum_truncates_wal_after_vacuum_and_incremental_vacuum(
    tmp_path, monkeypatch
) -> None:
    """maintain_vacuum runs PRAGMA wal_checkpoint(TRUNCATE) after both incremental_vacuum
    and full VACUUM when library.sqlite3 is in WAL mode."""
    import shutil
    from collections import namedtuple

    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(10**11, 10**9, 10 * 1024**3))

    # 1. Incremental vacuum in WAL mode shrinks -wal to 0 bytes.
    inc_base = tmp_path / "inc_cfg"
    inc_base.mkdir()
    root = config_root(monkeypatch, inc_base)
    store = LibraryStore(root)
    assert store.ensure_schema() is True
    wal_path = Path(f"{store.path}-wal")

    # Keep a helper connection open in WAL mode with autocheckpoint disabled so
    # -wal stays populated right up until maintain_vacuum() runs.
    writer = sqlite3.connect(store.path)
    try:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.executemany(
            "INSERT INTO idx_state(key, value) VALUES(?, ?)",
            [(f"wal_k_{i}", "v" * 2048) for i in range(150)],
        )
        writer.commit()
        writer.execute("DELETE FROM idx_state WHERE key LIKE 'wal_k_%'")
        writer.commit()
        assert wal_path.exists() and wal_path.stat().st_size > 0

        assert store.maintain_vacuum() == "incremental_vacuum"
        assert (not wal_path.exists()) or wal_path.stat().st_size == 0
    finally:
        writer.close()

    # 2. Full VACUUM conversion on legacy auto_vacuum=0 DB in WAL mode shrinks -wal to 0.
    legacy_root = tmp_path / "leg_wal_cfg"
    legacy_root.mkdir()
    legacy_db = legacy_root / "library" / "library.sqlite3"
    legacy_db.parent.mkdir(parents=True)
    legacy_wal = Path(f"{legacy_db}-wal")

    raw = sqlite3.connect(legacy_db)
    raw.execute("PRAGMA auto_vacuum=NONE")
    raw.execute("PRAGMA journal_mode=WAL")
    raw.execute("PRAGMA wal_autocheckpoint=0")
    raw.execute("CREATE TABLE seed_blob(id INTEGER PRIMARY KEY, body TEXT)")
    raw.executemany("INSERT INTO seed_blob(body) VALUES(?)", [("y" * 2048,) for _ in range(120)])
    raw.commit()
    raw.execute("DELETE FROM seed_blob")
    raw.commit()
    raw.close()

    legacy_store = LibraryStore(legacy_root)
    assert legacy_store.ensure_schema() is True
    # Ensure WAL is non-empty before VACUUM.
    holder = sqlite3.connect(legacy_db)
    try:
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("INSERT INTO seed_blob(body) VALUES(?)", ("z" * 4096,))
        holder.commit()
        holder.execute("DELETE FROM seed_blob")
        holder.commit()
        assert legacy_wal.exists() and legacy_wal.stat().st_size > 0
        assert (
            legacy_store.maintain_vacuum(
                full_vacuum_min_freelist_bytes=1, full_vacuum_min_freelist_ratio=0.01
            )
            == "vacuum"
        )
        assert (not legacy_wal.exists()) or legacy_wal.stat().st_size == 0

        # Non-blocking behind a pinning reader (no stall; busy_timeout restored).
        holder.execute("PRAGMA busy_timeout=4321")
        holder.execute("INSERT INTO seed_blob(body) VALUES(?)", ("p" * 4096,))
        holder.commit()
        reader = sqlite3.connect(legacy_db, isolation_level=None)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM seed_blob").fetchone()
            t0 = time.monotonic()
            LibraryStore._truncate_wal_if_wal(holder)
            assert time.monotonic() - t0 < 1.0
            assert holder.execute("PRAGMA busy_timeout").fetchone()[0] == 4321
        finally:
            reader.execute("ROLLBACK")
            reader.close()
    finally:
        holder.close()
