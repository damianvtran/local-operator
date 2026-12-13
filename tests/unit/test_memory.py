"""Synthetic stores only: prove persistence, negative residue and wire algebra."""

import asyncio
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from local_operator.harness.types import ToolContext
from local_operator.memory import (
    SESSION_EXPORT_NAME,
    MemoryError,
    MemoryIdentity,
    MemoryStore,
    _dump,
    parse_url,
)
from local_operator.tools.memory_tools import execute_memory


def fact(body="Release evidence lives at docs/release.md", **kwargs):
    return dict(title="Release evidence", body=body, tags=["release", "evidence", "docs"], **kwargs)


@pytest.fixture
def store(tmp_path):
    return MemoryStore(
        tmp_path / "cfg",
        MemoryIdentity("session-a", "team-a", "agent-a"),
        tmp_path / "sessions" / "session-a",
        origin="device-a",
    )


def test_store_recall_restart_and_optimistic_correction(store):
    first = store.put("session", fact())
    reopened = MemoryStore(store.root.parent, store.identity, store.session_dir, origin="device-a")
    assert reopened.search("releases")
    assert reopened.show("session", first["id"])["fact"]["body"] == fact()["body"]
    with pytest.raises(MemoryError, match="revision"):
        reopened.put(
            "session",
            fact("Corrected release location"),
            entity=first["id"],
            expected_version="stale",
        )
    after = reopened.put(
        "session",
        fact("Corrected release location"),
        entity=first["id"],
        expected_version=first["version"],
    )
    assert after["version"] != first["version"]
    assert reopened.show("session", first["id"])["fact"]["body"] == "Corrected release location"


@pytest.mark.parametrize("scope", ["session", "team", "agent", "global"])
def test_scope_filter_on_every_path(store, scope):
    entry = store.put(scope, fact())
    other = MemoryStore(store.root.parent, MemoryIdentity("other", "other", "other"))
    if scope == "global":
        assert other.search("release")
        assert other.show(scope, entry["id"])
    else:
        assert other.search("release") == []
        assert other.inventory(scope)["items"] == []
        with pytest.raises(MemoryError):
            other.show(scope, entry["id"])
        with pytest.raises(MemoryError):
            other.put(scope, fact(), entity=entry["id"], expected_version=entry["version"])
    with pytest.raises(MemoryError):
        store.show("global" if scope != "global" else "session", entry["id"])


def test_reserved_main_cannot_agent_scope(tmp_path):
    store = MemoryStore(tmp_path, MemoryIdentity("s", "", "main"))
    for action in (
        lambda: store.inventory("agent"),
        lambda: store.put("agent", fact()),
        lambda: store.show("agent", "x"),
    ):
        with pytest.raises(MemoryError, match="session or global"):
            action()
    assert not store.path.exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"body": "SSN 123-45-6789"},
        {"title": "passport number AB1234567"},
        {"tags": ["licence number A1234567"]},
        {"source": {"session": "s", "kind": "tool", "entry": "card number 4111 1111 1111 1111"}},
        {"aliases": ["mongodb://reader:synthetic-password@db.invalid/test"]},
        {"body": "Private file ~/.ssh/id_rsa"},
    ],
)
def test_sensitive_entire_field_rejection_leaves_no_residue(tmp_path, payload):
    store = MemoryStore(tmp_path, MemoryIdentity("s", "t", "a"))
    item = fact()
    item.update(payload)
    with pytest.raises(MemoryError):
        store.put("session", item)
    assert not store.root.exists()


def test_secret_name_and_safe_contact_allowed(store):
    item = store.put(
        "global", fact("Contact alice@example.invalid; passport stored as secret PASSPORT_NO")
    )
    assert store.show("global", item["id"])["fact"]["body"].endswith("PASSPORT_NO")


def test_no_whole_bank_and_bounded_recall(store):
    for n in range(25):
        store.put("global", fact(f"Release evidence number {n} is at docs/notes-{n}.md"))
    inventory = store.inventory()
    assert len(inventory["items"]) == 20
    assert all("body" not in row for row in inventory["items"])
    assert store.search("release", tokens=1) == []
    with pytest.raises(MemoryError):
        store.search("release", tokens=3201)
    # The refusal names the content-token bound and the overage (counts only).
    with pytest.raises(MemoryError, match=r"content tokens; the limit is 512 \(\d+ over\)"):
        store.put("global", fact("very long sentence " * 300))


def test_history_quota_refuses_without_eviction(store, monkeypatch):
    import local_operator.memory as memory

    first = store.put("session", fact())
    monkeypatch.setattr(memory, "MAX_OWNER_OPS", 1)
    with pytest.raises(MemoryError, match="quota"):
        store.put("session", fact("Another explicit fact"))
    assert store.inventory("session")["ops"] == 1
    assert store.show("session", first["id"])["fact"]["body"] == fact()["body"]


def test_concurrent_correction_exactly_one_wins(store):
    first = store.put("team", fact())

    def update(n):
        try:
            return store.put(
                "team",
                fact(f"Release corrected {n}"),
                entity=first["id"],
                expected_version=first["version"],
            )
        except MemoryError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(x is not None for x in pool.map(update, (1, 2))) == 1


def test_portable_session_rebuild_and_promotion(store, tmp_path):
    first = store.put("session", fact())
    store.put("team", fact("Team-only release evidence"))
    exported = (store.session_dir / SESSION_EXPORT_NAME).read_text()
    assert "Team-only" not in exported
    target = MemoryStore(tmp_path / "second", store.identity, store.session_dir, origin="device-b")
    target.import_session()
    assert target.show("session", first["id"])["fact"]["body"] == fact()["body"]
    target.import_session()
    assert target.inventory()["ops"] == 1
    promoted_dir = tmp_path / "promoted-session"
    promoted_dir.mkdir()
    shutil.copyfile(store.session_dir / SESSION_EXPORT_NAME, promoted_dir / SESSION_EXPORT_NAME)
    promoted = MemoryStore(
        tmp_path / "third", MemoryIdentity("new-session", "team-a", "agent-a"), promoted_dir
    )
    promoted.import_session()
    assert len(promoted.search("release", "session")) == 1
    assert promoted.inventory("session")["items"][0]["id"] != first["id"]
    promoted.import_session()
    assert promoted.inventory()["ops"] == 1


def test_tombstone_removes_all_bodies_and_search(store, tmp_path):
    first = store.put("session", fact("Unique forgotten body zebra"))
    changed = store.put(
        "session",
        fact("Second forgotten body zebra"),
        entity=first["id"],
        expected_version=first["version"],
    )
    store.put("session", {}, entity=first["id"], expected_version=changed["version"], forget=True)
    assert not store.search("zebra")
    assert "forgotten body" not in (store.session_dir / SESSION_EXPORT_NAME).read_text()
    with store.connection() as db:
        ops = store._ops(db, first["id"])
        assert all(op["fact"] is None for op in ops)
    assert store.show("session", first["id"])["status"] == "forgotten"
    clone = MemoryStore(tmp_path / "other", store.identity, store.session_dir)
    clone.import_session()
    assert not clone.search("zebra")
    for path in store.root.glob("memory.db*"):
        assert b"forgotten body" not in path.read_bytes()


def test_causal_conflict_retained_and_tombstone_order_independent(store, tmp_path):
    first = store.put("global", fact())
    with store.connection() as db:
        put = store._ops(db, first["id"])[0]
    second: dict[str, Any] = dict(
        put,
        op_id="other-op",
        origin_device="device-b",
        seq=1,
        hlc=[put["hlc"][0] + 1, 0, "device-b"],
        parents=[],
    )
    second["fact"] = dict(put["fact"], body="Independent release correction")
    second["body_sha"] = hashlib.sha256(_dump(second["fact"]).encode()).hexdigest()
    store.apply_ops([second])
    view = store.show("global", first["id"])
    assert len(view["conflicts"]) == 1
    assert view["fact"]["body"] == "Independent release correction"
    tomb = dict(
        put,
        op_id="tomb-op",
        origin_device="device-c",
        seq=1,
        hlc=[put["hlc"][0] - 1, 0, "device-c"],
        parents=[],
        kind="tombstone",
        fact=None,
    )
    for order in ([put, second, tomb], [tomb, second, put]):
        clone = MemoryStore(tmp_path / str(order[0]["op_id"]), store.identity)
        for op in order:
            clone.apply_ops([op])
        assert clone.show("global", first["id"])["status"] == "forgotten"
        assert not clone.search("release")
        assert clone.apply_ops(order) == 0


def test_invalid_batch_is_atomic_and_no_sensitive_residue(tmp_path, store):
    first = store.put("global", fact())
    with store.connection() as db:
        op = store._ops(db, first["id"])[0]
    bad = dict(op, op_id="bad", fact=dict(op["fact"], title="passport number AB1234567"))
    target = MemoryStore(tmp_path / "rejected", store.identity)
    with pytest.raises(MemoryError):
        target.apply_ops([op, bad])
    assert not target.root.exists()
    with pytest.raises(MemoryError, match="origin"):
        target.apply_ops([op], origins={"device-b"})
    assert not target.root.exists()


def test_exact_dedup_preserves_near_duplicate_contradictions(store):
    first = store.put("session", fact("Deploy Mercury on Friday", subject="Mercury"))
    assert (
        store.put("session", fact("Deploy Mercury on Friday", subject="Mercury"))["id"]
        == first["id"]
    )
    other = store.put("session", fact("Do not deploy Mercury on Friday", subject="Mercury"))
    assert other["id"] != first["id"]
    assert len(store.search("Mercury Friday")) == 2


def test_only_explicit_same_scope_replacement_suppresses_old_recall(store):
    first = store.put("session", fact("Mercury launches Friday", subject="Mercury"))
    other = store.put("session", fact("Mercury launches Monday", subject="Mercury"))
    assert len(store.search("Mercury launches")) == 2
    latest = store.put(
        "session", fact("Mercury launches Tuesday", subject="Mercury", replaces=first["id"])
    )
    ids = {row["id"] for row in store.search("Mercury launches")}
    assert first["id"] not in ids and other["id"] in ids and latest["id"] in ids
    assert store.show("session", first["id"])["fact"]["body"].endswith("Friday")
    with pytest.raises(MemoryError, match="same authorized scope"):
        store.put("global", fact("Mercury launches Wednesday", replaces=other["id"]))


def test_related_is_one_hop_scope_bound_and_newest_first(store):
    first = store.put("session", fact("Source docs/shared.md", created_at=100))
    second = store.put("session", fact("Decision docs/shared.md and docs/hop.md", created_at=200))
    third = store.put("session", fact("Neighbor docs/shared.md", created_at=300))
    store.put("global", fact("Private foreign association docs/shared.md", created_at=400))
    store.put("session", fact("Two-hop association docs/hop.md", created_at=500))
    related = store.related("session", first["id"])
    assert [row["id"] for row in related] == [third["id"], second["id"]]
    assert "related" not in store.show("session", first["id"])
    with pytest.raises(MemoryError):
        store.related("global", first["id"])


def test_actual_read_write_edit_routes(store):
    store.root.parent.mkdir(parents=True, exist_ok=True)
    (store.root.parent / "config.yml").write_text(
        json.dumps({"values": {"memory": {"enabled": True}}})
    )
    from local_operator.tools.builtin import execute_edit, execute_read, execute_write

    context = ToolContext(
        session_id="session-a",
        team_id="team-a",
        agent_id="agent-a",
        memory_config_dir=str(store.root.parent),
        session_dir=str(store.session_dir),
    )

    async def run():
        created = await execute_write(
            "w", {"path": "memory://session", "content": json.dumps(fact())}, None, None, context
        )
        assert not created.is_error, created
        item = json.loads(str(getattr(created.content[0], "text", "")))
        shown = await execute_read(
            "r", {"path": "memory://session/" + item["id"]}, None, None, context
        )
        assert not shown.is_error, shown
        assert str(fact()["body"]) in str(getattr(shown.content[0], "text", ""))
        changed = await execute_edit(
            "e",
            {
                "path": "memory://session/" + item["id"],
                "old_text": item["version"],
                "new_text": json.dumps(fact("Corrected through actual edit tool")),
            },
            None,
            None,
            context,
        )
        assert not changed.is_error, changed
        rejected = await execute_memory(
            "bad",
            "write",
            {"path": "memory://agent", "content": json.dumps(fact("SSN 123-45-6789"))},
            context,
        )
        assert rejected.is_error
        assert "123-45" not in str(getattr(rejected.content[0], "text", ""))

    asyncio.run(run())


@pytest.mark.parametrize(
    "url",
    [
        "memory://other/x",
        "memory://session/../x",
        "memory://session/a/b",
        "memory://global/x#y",
        "memory://agent?owner=other",
    ],
)
def test_no_cross_owner_addressing(url):
    with pytest.raises((MemoryError, ValueError)):
        parse_url(url)


def test_search_honors_limit_above_ten(store):
    """Parameterizing the SQL pool fixes the old hardcoded ``LIMIT 10`` ceiling."""
    for i in range(16):
        store.put(
            "session",
            {
                "title": f"Zephyr checkpoint {i}",
                "body": f"Zephyr milestone note {i}",
                "tags": ["zephyr", f"item{i}"],
            },
        )
    hits_15 = store.search("Zephyr", scope="session", tokens=3200, limit=15)
    hits_20 = store.search("Zephyr", scope="session", tokens=3200, limit=20)
    assert len(hits_15) == 15
    assert len(hits_20) == 16


def test_search_composite_reranker_authority_recency_and_capped_recall(store):
    """Composite reranker combines BM25, authority, recency, scope, and capped recall."""
    import time

    now = time.time()
    # 1. Authority: active > candidate on identical text, and pinned+verified > plain.
    cand = store.put(
        "session",
        {
            "title": "Quasar policy",
            "body": "Quasar canary policy applies everywhere.",
            "status": "candidate",
            "created_at": now - 60,
        },
    )
    plain = store.put(
        "session",
        {
            "title": "Quasar policy",
            "body": "Quasar canary policy applies everywhere.",
            "status": "active",
            "source": {"author": "user"},
            "created_at": now - 60,
        },
    )
    pinned_verified = store.put(
        "session",
        {
            "title": "Quasar policy",
            "body": "Quasar canary policy applies everywhere.",
            "status": "active",
            "pinned": True,
            "verified_at": now - 60,
            "source": {"author": "agent"},
            "created_at": now - 60,
        },
    )
    # Before any read, searching must not materialize ``recall_stats``.
    order = [item["id"] for item in store.search("Quasar policy", scope="session", limit=10)]
    assert order == [pinned_verified["id"], plain["id"], cand["id"]]
    with store.connection() as db:
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_stats'"
        ).fetchone()

    # 2. Recency: fresher fact outranks an otherwise identical older fact.
    old = store.put(
        "session",
        {
            "title": "Nebula routing",
            "body": "Nebula routing defaults to regional queue.",
            "created_at": now - 90 * 86400,
        },
    )
    fresh = store.put(
        "session",
        {
            "title": "Nebula routing",
            "body": "Nebula routing defaults to regional queue.",
            "source": {"author": "agent"},
            "created_at": now - 60,
        },
    )
    assert [i["id"] for i in store.search("Nebula routing", scope="session", limit=5)] == [
        fresh["id"],
        old["id"],
    ]

    # 3. Anti-runaway recall boost: high recall_stats.n (+15% cap) cannot drown out
    # a much stronger lexical BM25 match, but lifts ties among equal matches.
    # Add neutral filler rows so FTS5 IDF differentiates strong vs weak matches.
    for n in range(12):
        store.put(
            "session",
            {
                "title": f"Unrelated filler {n}",
                "body": f"Distinct background text number {n}.",
            },
        )
    weak_popular = store.put(
        "session",
        {
            "title": "General note",
            "body": "Long unrelated narrative paragraph covering kitchen supplies, travel "
            "itineraries, gardening notes, and one passing mention of Solenoid.",
            "created_at": now - 60,
        },
    )
    strong_exact = store.put(
        "session",
        {
            "title": "Solenoid calibration",
            "body": "Solenoid calibration offset is 4.2ms.",
            "tags": ["solenoid", "calibration"],
            "created_at": now - 60,
        },
    )
    store.begin_recall_turn("t1")
    store.note_recall([weak_popular["id"]])
    with store.connection() as db:
        db.execute(
            "UPDATE recall_stats SET n=700, last_at=? WHERE entity=?",
            (now, weak_popular["id"]),
        )
        db.commit()
    hits = [i["id"] for i in store.search("Solenoid calibration", scope="session", limit=5)]
    assert hits[0] == strong_exact["id"]

    # On equal matches, recall_stats lifts the recalled fact above an unrecalled twin.
    twin_a = store.put(
        "global",
        {
            "title": "Helios endpoint",
            "body": "Helios endpoint uses port 9443.",
            "source": {"author": "user"},
            "created_at": now - 60,
        },
    )
    twin_b = store.put(
        "global",
        {
            "title": "Helios endpoint",
            "body": "Helios endpoint uses port 9443.",
            "source": {"author": "agent"},
            "created_at": now - 60,
        },
    )
    store.begin_recall_turn("t2")
    store.note_recall([twin_a["id"]])
    with store.connection() as db:
        db.execute("UPDATE recall_stats SET n=20, last_at=? WHERE entity=?", (now, twin_a["id"]))
        db.commit()
    assert store.search("Helios endpoint", scope="global", limit=2)[0]["id"] == twin_a["id"]
    assert twin_b["id"] in [i["id"] for i in store.search("Helios endpoint", scope="global")]

    # 4. Unscoped search applies a small session boost over an identical global fact.
    g_fact = store.put(
        "global",
        {
            "title": "Aurora cadence",
            "body": "Aurora cadence runs every Tuesday morning.",
            "created_at": now - 60,
        },
    )
    s_fact = store.put(
        "session",
        {
            "title": "Aurora cadence",
            "body": "Aurora cadence runs every Tuesday morning.",
            "created_at": now - 60,
        },
    )
    unscoped = [i["id"] for i in store.search("Aurora cadence", scope=None, limit=5)]
    assert unscoped[:2] == [s_fact["id"], g_fact["id"]]

    # 5. Corrupted negative ``recall_stats.n`` must clamp to 0 instead of raising ValueError.
    with store.connection() as db:
        db.execute("UPDATE recall_stats SET n=-5 WHERE entity=?", (twin_a["id"],))
        db.commit()
    assert store.search("Helios endpoint", scope="global", limit=2)


def test_suggestion_preview_strips_preambles_preserves_topics_and_enriches_short_titles(store):
    """``_suggestion_preview`` makes suggestions readable without mutating stored titles."""
    from local_operator.compaction.tokens import count_text_tokens
    from local_operator.memory import (
        SUGGESTION_TOKENS,
        _suggestion_preview,
        suggest_line,
        suggestion_block,
    )

    # 1. Verbose attribution/date/meta preambles strip to substantive post-colon body.
    cases = [
        (
            "Operator decision (2026-11-15, Damian, answer to ask a-856f): No need for Touch ID",
            "Operator decision (2026-11-15, Damian, answer to ask a-856f): No need for "
            "Secure-Enclave re-key of the operator app; keep existing Keychain flow.",
            "No need for Secure-Enclave re-key",
        ),
        (
            "Operator standing directive (2026-10-12): Verify live",
            "Operator standing directive (2026-10-12): Always run live smoke checks before ship.",
            "Always run live smoke checks before ship.",
        ),
        (
            "Damian (2026-11-23, ask a-073d): Staging port",
            "Damian (2026-11-23, ask a-073d): Switch staging port to 8443 for TLS testing.",
            "Switch staging port to 8443 for TLS testing.",
        ),
        (
            "Standing permission (Damian, 2026-11-13): Auto-merge C0",
            "Standing permission (Damian, 2026-11-13): "
            "Auto-merge C0 doc typo fixes after green CI.",
            "Auto-merge C0 doc typo fixes after green CI.",
        ),
        (
            "2026-10-24: Migrated region",
            "2026-10-24: Migrated staging cluster to ca-central-1.",
            "Migrated staging cluster to ca-central-1.",
        ),
        (
            "Lesson (incident review): Lockfiles",
            "Lesson (incident review): Never copy node_modules across worktrees.",
            "Never copy node_modules across worktrees.",
        ),
    ]
    for title, body, expected_prefix in cases:
        preview = _suggestion_preview(title, body)
        assert preview.startswith(expected_prefix), (title, preview)
        assert len(preview) <= 96

    # 2. Genuine topic prefixes and ``<Topic> (<qualifier>):`` / ``User preference on ...:``
    # titles MUST stay untouched.
    untouched = [
        "Minerva QA: Staging uses ca-central-1 and deploys run Tuesdays",
        "Radient stack: Go API backed by Postgres and Redis",
        "Minerva (prod-2): API runs in ca-central-1",
        "Postgres (staging): port 5432 on internal subnet",
        "Radient (staging): Go API backed by Postgres",
        "Passport (Canadian): renew before March 2027",
        "Docker (macOS): use Colima instead of Docker Desktop",
        "User preference on coffee: dark roast beans only",
        "User note about Elara: lives in Dunedin, New Zealand",
    ]
    for topic in untouched:
        assert _suggestion_preview(topic, topic) == topic, topic

    # 3. Short distinct labels (<32 chars) append a body snippet (stripping any verbose
    # preamble from the body first); redundant prefixes do not double-prefix.
    enriched = _suggestion_preview(
        "Personal memory boundaries",
        "Global memory is only for durable personal facts, never task progress.",
    )
    assert enriched.startswith("Personal memory boundaries — Global memory")
    assert len(enriched) <= 100
    enriched_clean_body = _suggestion_preview(
        "Keychain policy",
        "Operator decision (2026-11-15, Damian): Keep Keychain signing without Touch ID.",
    )
    assert enriched_clean_body == "Keychain policy — Keep Keychain signing without Touch ID."
    assert (
        _suggestion_preview("Mercury deployment", "Mercury deployment proof docs/proof.md")
        == "Mercury deployment"
    )
    # Case 3 fallback normalizes Unicode line separators before ``ensure_ascii=False``.
    norm_fallback = _suggestion_preview(
        "Long descriptive topic title\u2028spanning two lines\u2029here",
        "Long descriptive topic title spanning two lines here",
    )
    assert "\u2028" not in norm_fallback and "\u2029" not in norm_fallback

    # 4. End-to-end ``search(suggest=True)`` populates ``preview`` and respects 180 tokens,
    # while ``suggest_line`` stays backwards-compatible when ``preview`` is absent.
    store.put(
        "global",
        {
            "title": "Operator directive (2026-11-15, Damian): Keychain policy",
            "body": "Operator directive (2026-11-15, Damian): Keep Keychain flow for "
            "Kestrel desktop without Secure-Enclave re-key.",
            "tags": ["kestrel", "keychain", "policy"],
        },
    )
    items = store.search("Kestrel keychain policy", tokens=SUGGESTION_TOKENS, limit=3, suggest=True)
    assert len(items) == 1
    assert items[0]["preview"].startswith("Keep Keychain flow for Kestrel desktop")
    rendered = suggestion_block(suggest_line(items[0]))
    assert "Keep Keychain flow for Kestrel desktop" in rendered
    assert "Operator directive" not in rendered
    assert count_text_tokens(rendered) <= SUGGESTION_TOKENS

    legacy_item = {
        "id": "abc",
        "scope": "global",
        "title": "Plain title",
        "status": "active",
    }
    assert '"Plain title"' in suggest_line(legacy_item)
