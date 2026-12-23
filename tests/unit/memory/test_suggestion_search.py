"""The suggestion search does per-term work once, and returns exactly what it did before.

``memory_capture._session_tail`` runs ``search(suggest=True)`` before every model call.
It used to ask FTS about every (candidate row, term) pair and to walk the owner's whole
journal per matching row, which cost seconds per call on a real store. The rewrite is
only acceptable if it is invisible in the results, so:

- ``_reference_search`` below is the ORIGINAL algorithm, kept verbatim as the oracle for
  randomized stores;
- the cost is pinned by counting statements and reading the query plan, never by a clock.
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import time
from collections import Counter
from typing import Any

import pytest

from local_operator import memory as memory_module
from local_operator.compaction.tokens import count_text_tokens
from local_operator.memory import (
    STOP_WORDS,
    SUGGESTION_TOKENS,
    MemoryIdentity,
    MemoryStore,
    _suggestion_key,
    _suggestion_preview,
    origin_label,
    suggest_line,
    suggestion_block,
)

NOW = 1_800_000_000.0

_REFERENCE_NOT_REPLACED = (
    "NOT EXISTS (SELECT 1 FROM ops p "
    "JOIN causal_edges e ON e.parent=p.op_id JOIN ops child ON child.op_id=e.op_id "
    "WHERE p.entity_id=c.entity_id AND child.entity_id<>c.entity_id "
    "AND p.scope=c.scope AND p.owner=c.owner "
    "AND child.scope=c.scope AND child.owner=c.owner)"
)


def _reference_search(
    store: MemoryStore,
    query: str,
    scope: str | None,
    *,
    tokens: int,
    limit: int,
    seen_by: Counter[str],
) -> list[dict[str, Any]]:
    """The suggestion branch of ``MemoryStore.search`` as of 093eb0104d8.

    ``seen_by`` counts why rows were admitted or refused, so the test can prove its
    random stores reach every branch instead of agreeing on empty lists.
    """
    where, values = store._where(scope)
    words = [t.lower() for t in re.findall(r"[\w]+", query) if len(t) >= 2]
    terms = list(dict.fromkeys(t for t in words if t not in STOP_WORDS))[:24]
    if not terms:
        seen_by["no terms"] += 1
        return []
    now = time.time()
    with store.connection() as db:
        rows = db.execute(
            "SELECT c.entity_id,c.scope,c.op_id,c.fact,bm25(recall,0,4.0,2.0,1.0) "
            "FROM recall JOIN current c ON c.entity_id=recall.entity_id "
            f"WHERE recall MATCH ? AND {where} AND {_REFERENCE_NOT_REPLACED} "
            "AND (json_extract(c.fact,'$.expires_at') IS NULL "
            "OR json_extract(c.fact,'$.expires_at')>?) "
            "AND (?=0 OR json_extract(c.fact,'$.status')<>'disputed') "
            "ORDER BY bm25(recall,0,4.0,2.0,1.0) * "
            "(CASE WHEN json_extract(c.fact,'$.status')='candidate' THEN 0.72 ELSE 1.0 END), "
            "json_extract(c.fact,'$.created_at') DESC, "
            "c.entity_id DESC LIMIT ?",
            [" OR ".join('"' + t + '"' for t in terms), *values, now, 1, max(limit * 5, 50)],
        ).fetchall()
        counts = {
            str(row[0]): max(0, int(row[1] or 0))
            for row in db.execute("SELECT entity, n FROM recall_stats")
        }
        ranked = []
        for row in rows:
            fact = json.loads(row[3])
            rel = max(0.0, -float(row[4]))
            status = fact.get("status")
            mult = 1.0 if status == "active" else (0.72 if status == "candidate" else 0.65)
            if fact.get("pinned"):
                mult *= 1.15
            if fact.get("verified_at") is not None:
                mult *= 1.08
            ts = max(
                float(fact.get("verified_at") or 0),
                float(fact.get("source_time") or 0),
                float(fact.get("created_at") or 0),
            )
            age_days = max(0.0, (now - ts) / 86400.0) if ts > 0 else 1e6
            half_life = 30.0 if row[1] == "session" else 180.0
            recency = 1.0 + 0.20 * (0.5 ** (age_days / half_life))
            recall = 1.0 + min(0.15, 0.05 * math.log1p(counts.get(row[0], 0)))
            scope_mult = 1.05 if (scope is None and row[1] == "session") else 1.0
            score = rel / (rel + 2.0) * mult * recency * recall * scope_mult
            ranked.append((score, float(fact.get("created_at") or 0), str(row[0]), row, fact))
        ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        result: list[dict[str, Any]] = []
        block = ""
        seen: set[str] = set()
        authorized = db.execute(f"SELECT count(*) FROM current WHERE {where}", values).fetchone()[0]
        for _score, _created, _entity, row, fact in ranked:
            hits = []
            specific = False
            for term in terms:
                if db.execute(
                    "SELECT 1 FROM recall WHERE entity_id=? AND recall MATCH ?",
                    (row[0], '"' + term + '"'),
                ).fetchone():
                    hits.append(term)
                    freq = db.execute(
                        "SELECT count(*) FROM recall JOIN current c "
                        "ON c.entity_id=recall.entity_id WHERE recall MATCH ? "
                        f"AND {where}",
                        ['"' + term + '"', *values],
                    ).fetchone()[0]
                    specific |= len(term) >= 4 and freq <= max(2, authorized * 0.01)
            coverage = len(hits) / len(terms)
            broad = len(hits) >= 2 and coverage >= 0.4
            if not (broad or (specific and coverage >= 0.5)):
                seen_by["common single hit" if coverage >= 0.5 else "low coverage"] += 1
                continue
            seen_by["broad" if broad else "rare single hit"] += 1
            key = _suggestion_key(fact)
            if key in seen:
                seen_by["duplicate"] += 1
                continue
            seen.add(key)
            item = {
                "id": row[0],
                "scope": row[1],
                "version": row[2],
                "title": fact["title"],
                "status": fact["status"],
                "origin": origin_label(fact),
                "untrusted": True,
                "preview": _suggestion_preview(fact["title"], fact["body"]),
            }
            line = suggest_line(item)
            if count_text_tokens(suggestion_block(block + line)) <= tokens:
                result.append(item)
                block += line
            else:
                seen_by["over budget"] += 1
            if len(result) >= min(limit, 3):
                seen_by["early exit"] += 1
                break
        return result


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "cfg", MemoryIdentity("s-one", "t", "a"), origin="sg-device")


#: Inflections share a porter stem ("deploy"), and the stop words prove both sides drop them.
_COMMON = "deploy deploys deployed deploying release releases releasing cache caches".split()
_WORDS = (
    _COMMON
    + "mercury gateway tokens token relay is the mesh io café naïve 日本 snake_case v2 db".split()
)


def _fill(store: MemoryStore, rnd: random.Random, size: int) -> None:
    """Write rows straight into the tables, so a store of any shape costs one transaction.

    ``put`` cannot make most of these cheaply (already expired, foreign owners, bulk),
    and search reads only these tables.
    """
    owners = [("global", "global"), ("session", "s-one"), ("session", "s-two"), ("team", "t")]
    # A word that is rare in a store is what decides a one-hit row.
    words = _WORDS + [f"rare{n}" for n in range(12)]
    bodies: list[str] = []
    ops: list[tuple[str, str, str]] = []
    with store.connection() as db:
        db.execute(memory_module._RECALL_STATS_SCHEMA)
        for n in range(size):
            scope, owner = rnd.choice(owners)
            pool = words if rnd.random() < 0.5 else _COMMON
            body = " ".join(rnd.choices(pool, k=rnd.choice((2, 6, 25))))
            if bodies and rnd.random() < 0.2:
                body = rnd.choice(bodies)
            bodies.append(body)
            entity, op_id = f"e{rnd.getrandbits(40):010x}{n}", f"op{n}"
            created = NOW - rnd.choice((0, 5, 90, 400)) * 86400.0
            fact = {
                "title": " ".join(rnd.choices(pool, k=rnd.choice((1, 3, 14)))),
                "body": body,
                "tags": rnd.sample(words, 2),
                "aliases": [],
                "source": {"kind": "observed"},
                "status": rnd.choice(("active", "active", "candidate", "candidate", "disputed")),
                "verified_at": rnd.choice((None, None, created + 60)),
                "expires_at": rnd.choice((None, None, None, NOW - 1, NOW + 1)),
                "pinned": rnd.random() < 0.15,
                "subject": "",
                "created_at": created,
                "source_time": rnd.choice((None, created - 86400)),
                "replaces": "",
            }
            db.execute(
                "INSERT INTO ops VALUES (?,?,?,?,?,?,'put','{}')",
                (op_id, entity, "sg", n + 1, scope, owner),
            )
            db.execute(
                "INSERT INTO current VALUES (?,?,?,?,?,1)",
                (entity, scope, owner, op_id, json.dumps(fact)),
            )
            db.execute(
                "INSERT INTO recall VALUES (?,?,?,?)",
                (entity, fact["title"], " ".join(fact["tags"]), body),
            )
            if ops and rnd.random() < 0.15:
                # An explicit replacement; across owners it must NOT hide the target.
                db.execute("INSERT INTO causal_edges VALUES (?,?)", (op_id, rnd.choice(ops)[0]))
            if rnd.random() < 0.2:
                db.execute(
                    "INSERT INTO recall_stats VALUES (?,?,?)", (entity, NOW, rnd.randint(1, 40))
                )
            ops.append((op_id, scope, owner))
        db.commit()


def test_suggestions_are_identical_to_the_per_row_algorithm(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_module.time, "time", lambda: NOW)
    rnd = random.Random(20261222)
    reached: Counter[str] = Counter()
    returned = 0
    for case in range(40):
        store = MemoryStore(
            tmp_path / f"cfg{case}", MemoryIdentity("s-one", "t", "a"), origin="sg-device"
        )
        _fill(store, rnd, rnd.choice((1, 8, 40, 120)))
        for _ in range(12):
            words = rnd.choices(
                _WORDS + [f"rare{n}" for n in range(12)] + ["the", "is", "absent", "__", "Deploy!"],
                k=rnd.choice((1, 1, 2, 2, 3, 5, 12, 40)),
            )
            query = rnd.choice((" ", ", ", " - ")).join(words)
            scope = rnd.choice((None, None, "session", "global", "team"))
            tokens = rnd.choice((SUGGESTION_TOKENS, SUGGESTION_TOKENS, 60, 25))
            limit = rnd.choice((3, 3, 1, 12))
            expected = _reference_search(
                store, query, scope, tokens=tokens, limit=limit, seen_by=reached
            )
            actual = store.search(query, scope, tokens=tokens, limit=limit, suggest=True)
            assert actual == expected, (case, query, scope, tokens, limit)
            returned += len(actual)
    # Agreement on nothing proves nothing: every admission outcome must have occurred.
    assert returned > 200
    for branch in (
        "no terms",
        "broad",
        "rare single hit",
        "common single hit",
        "low coverage",
        "duplicate",
        "over budget",
        "early exit",
    ):
        assert reached[branch] > 0, (branch, reached)


@pytest.fixture
def statements(monkeypatch):
    """SQL text this process sends through ``MemoryStore`` connections."""
    sent: list[str] = []
    real_connect = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        db = real_connect(*args, **kwargs)
        # FTS5 reports its own shadow-table reads as "-- ..." comments; those scale with
        # the index by design and are not statements this code issues.
        db.set_trace_callback(lambda sql: None if sql.startswith("--") else sent.append(sql))
        return db

    monkeypatch.setattr(memory_module.sqlite3, "connect", connect)
    return sent


def _uniform(store: MemoryStore, count: int, body: str) -> None:
    with store.connection() as db:
        for n in range(count):
            fact = {
                "title": f"Note {n}",
                "body": f"{body} item{n}",
                "source": {"kind": "observed"},
                "status": "active",
                "expires_at": None,
                "created_at": NOW,
            }
            db.execute(
                "INSERT INTO ops VALUES (?,?,'sg',?,'session','s-one','put','{}')",
                (f"op{n}", f"e{n}", n + 1),
            )
            db.execute(
                "INSERT INTO current VALUES (?,'session','s-one',?,?,1)",
                (f"e{n}", f"op{n}", json.dumps(fact)),
            )
            db.execute(
                "INSERT INTO recall VALUES (?,?,'',?)", (f"e{n}", fact["title"], fact["body"])
            )
        db.commit()


@pytest.mark.parametrize(
    "query",
    [
        # Nothing is admitted, so every candidate is judged: the most expensive case.
        "deploy " + " ".join(f"absent{n}" for n in range(30)),
        # Two terms, one hit: the only shape whose admission reads a term frequency.
        "deploy absent",
    ],
)
def test_statement_count_does_not_grow_with_the_candidates(tmp_path, statements, query):
    counts = []
    for size in (2, 60):
        store = MemoryStore(
            tmp_path / f"cfg{size}", MemoryIdentity("s-one", "", ""), origin="sg-device"
        )
        # Three extra rows keep "deploy" above the rarity floor of 2, so no row is admitted early.
        _uniform(store, size + 3, "deploy")
        statements.clear()
        assert store.search(query, tokens=SUGGESTION_TOKENS, limit=3, suggest=True) == []
        counts.append(len(statements))
    assert counts[0] == counts[1], counts
    per_term = [sql for sql in statements if sql.startswith("SELECT rowid FROM recall")]
    assert len(per_term) == min(24, len(query.split()))
    assert sum("LIMIT" in sql and "SELECT 1 FROM recall" in sql for sql in statements) <= 1


def test_replacement_check_reads_one_entity_not_the_owners_journal(store, statements):
    """The planner must not pick ``ops_owner``: that walks every op of the owner per row."""
    _uniform(store, 5, "deploy")
    statements.clear()
    store.search("deploy", tokens=SUGGESTION_TOKENS, limit=3, suggest=True)
    ranking = next(sql for sql in statements if "NOT EXISTS (SELECT 1 FROM ops p" in sql)
    with store.connection() as db:
        plan = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + ranking)]
    assert any("SEARCH p USING INDEX ops_entity" in step for step in plan), plan
    assert not any("ops_owner" in step for step in plan), plan


def test_a_concurrent_revision_does_not_lose_a_hit(store, monkeypatch):
    """The ranking and per-term reads share one snapshot.

    They are joined on ``recall.rowid``, and revising a fact re-inserts its row under a
    new one, so a write landing between the two reads must not be half visible.
    """
    _uniform(store, 3, "deploy gateway")
    real_connect = sqlite3.connect
    wrote: list[str] = []

    def revise(sql: str) -> None:
        if wrote or not sql.startswith("SELECT rowid FROM recall"):
            return
        wrote.append(sql)
        other = real_connect(store.path)
        row = other.execute("SELECT * FROM recall WHERE entity_id='e0'").fetchone()
        other.execute("DELETE FROM recall WHERE entity_id='e0'")
        other.execute("INSERT INTO recall VALUES (?,?,?,?)", row)
        other.commit()
        other.close()

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        db = real_connect(*args, **kwargs)
        db.set_trace_callback(revise)
        return db

    monkeypatch.setattr(memory_module.sqlite3, "connect", connect)
    found = store.search("deploy gateway", tokens=SUGGESTION_TOKENS, limit=3, suggest=True)
    assert wrote
    assert {item["id"] for item in found} == {"e0", "e1", "e2"}
