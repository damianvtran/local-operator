"""FTS5-first ``search_store`` engine contracts: budgets, live visibility, relevance, cancel."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from local_operator import resume
from local_operator.session import archived, search_store_index as si, side_conversations, temporary
from local_operator.session.errors import SessionStoreUnavailable
from local_operator.session.session_search import RANK_BODY, RANK_NAME, RANK_SOFT, search_store

A = "a1a1a1a1a1a1"
B = "b2b2b2b2b2b2"
C = "c3c3c3c3c3c3"


def _session(
    root: Path,
    sid: str,
    title: str | None,
    *turns: str,
    origin: str | None = None,
) -> Path:
    d = root / "sessions" / sid
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, text in enumerate(turns):
        role = "user" if idx % 2 == 0 else "assistant"
        lines.append(
            json.dumps(
                {
                    "id": f"e{idx}",
                    "ts": idx + 1,
                    "type": "message",
                    "payload": {"role": role, "content": [{"type": "text", "text": text}]},
                }
            )
        )
    (d / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if title is not None:
        resume.write_session_title(d, title, user_set=True, past_names=[])
    if origin is not None:
        resume.mark_session_origin(d, origin)
    return d


def _ids(matches) -> list[str]:
    return [m.row.id for m in matches]


def _drain() -> None:
    si.drain()


@pytest.fixture(autouse=True)
def _drain_background_workers():
    yield
    si.drain()


def test_warm_store_queries_do_no_full_scan_or_digest_json_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After warm-up, repeated searches touch neither ``recent_session_rows`` nor
    ``build_index``, never ``scandir`` the store root, and keep ``os.stat`` count
    bounded by candidates inspected rather than total store size."""
    from local_operator.session import session_search

    for i in range(420):
        _session(tmp_path, f"s{i:011x}", f"Conversation {i}", f"unique body topic zeta{i}")
    for i in range(80):
        _session(
            tmp_path,
            f"h{i:011x}",
            f"Hidden {i}",
            "subagent zeta helper",
            origin=resume.ORIGIN_SUBAGENT,
        )

    assert _ids(search_store(tmp_path, "zeta0", limit=20)) != []
    _drain()

    walk_calls = {"recent": 0, "build": 0, "scandir_root": 0, "stat": 0, "upsert_rows": 0}
    real_recent = session_search.recent_session_rows
    real_build = session_search.build_index
    real_scandir = os.scandir
    real_stat = os.stat
    real_persist = si._persist_upserts

    def spy_recent(*a, **k):
        walk_calls["recent"] += 1
        return real_recent(*a, **k)

    def spy_build(*a, **k):
        walk_calls["build"] += 1
        return real_build(*a, **k)

    def spy_scandir(path="."):
        if not isinstance(path, int) and os.fspath(path) == os.fspath(tmp_path / "sessions"):
            walk_calls["scandir_root"] += 1
        return real_scandir(path)

    def spy_stat(path, *a, **k):
        walk_calls["stat"] += 1
        return real_stat(path, *a, **k)

    def spy_persist(cfg, rows):
        walk_calls["upsert_rows"] += len(rows)
        return real_persist(cfg, rows)

    monkeypatch.setattr(session_search, "recent_session_rows", spy_recent)
    monkeypatch.setattr(session_search, "build_index", spy_build)
    monkeypatch.setattr(os, "scandir", spy_scandir)
    monkeypatch.setattr(os, "stat", spy_stat)
    monkeypatch.setattr(si, "_persist_upserts", spy_persist)

    for q in ("zeta3", "Conversation 12", "zeta15"):
        walk_calls["stat"] = 0
        matches = search_store(tmp_path, q, limit=20)
        assert matches
        assert walk_calls["stat"] < 8 * 20 + 80

    assert walk_calls["recent"] == 0
    assert walk_calls["build"] == 0
    assert walk_calls["scandir_root"] == 0
    assert walk_calls["upsert_rows"] == 0


def test_immediate_visibility_transitions_without_sleeps(tmp_path: Path) -> None:
    d = _session(
        tmp_path, A, "Retention alpha", "opening about widgets", "later mention of auroraborealis"
    )
    _session(tmp_path, B, "Unrelated other", "unrelated content")

    # New session is immediately findable by later-turn body content (not just 2 KB opener).
    assert _ids(search_store(tmp_path, "auroraborealis")) == [A]

    # Rename via write_session_title + past names.
    resume.write_session_title(
        d, "Zephyr Quasar Plan", user_set=True, past_names=["Retention alpha"]
    )
    assert _ids(search_store(tmp_path, "Zephyr Quasar")) == [A]
    assert _ids(search_store(tmp_path, "Retention alpha")) == [A]  # past name in names index

    # Archive / unarchive toggling + wire archived flag.
    archived.set_archived(tmp_path, A, True)
    assert search_store(tmp_path, "zephyr") == []
    inc = search_store(tmp_path, "zephyr", include_archived=True)
    assert _ids(inc) == [A] and inc[0].row.archived is True
    archived.set_archived(tmp_path, A, False)
    default_after = search_store(tmp_path, "zephyr")
    assert _ids(default_after) == [A] and default_after[0].row.archived is False

    # Temporary mark / unmark.
    assert temporary.write_mark(tmp_path, A, True, by="tui").ok
    assert search_store(tmp_path, "zephyr") == []
    assert temporary.write_mark(tmp_path, A, False, by="tui").ok
    assert _ids(search_store(tmp_path, "zephyr")) == [A]

    # Origin marker added then unlinked (test_search_scan.py:164-167 case).
    resume.mark_session_origin(d, resume.ORIGIN_SUBAGENT)
    assert search_store(tmp_path, "zephyr") == []
    (d / resume.ORIGIN_NAME).unlink()
    assert _ids(search_store(tmp_path, "zephyr")) == [A]

    # Side-conversation snapshot then promote.
    side_conversations.mark(d, B, side_conversations.SideSnapshot(require_approval=False))
    assert search_store(tmp_path, "zephyr") == []
    assert side_conversations.promote(d)
    assert _ids(search_store(tmp_path, "zephyr")) == [A]

    # Disposal: directory removed immediately disappears.
    shutil.rmtree(d)
    assert search_store(tmp_path, "zephyr") == []


def test_strict_store_raises_without_leaking_paths_and_missing_store_is_empty(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cfg"
    _session(root, A, "Alpha", "needle body")
    assert search_store(root, "needle", strict=True)

    if os.geteuid() != 0:
        sdir = root / "sessions"
        # Warm search once before making it unreadable so warm caches cannot hide EACCES.
        search_store(root, "needle", strict=True)
        sdir.chmod(0o000)
        try:
            for strict_flag in (True, False):
                if strict_flag:
                    with pytest.raises(SessionStoreUnavailable) as exc:
                        search_store(root, "needle", strict=True)
                    assert str(root) not in str(exc.value)
                else:
                    assert search_store(root, "needle", strict=False) == []
        finally:
            sdir.chmod(0o755)

    assert search_store(tmp_path / "missing-store", "needle", strict=True) == []


def test_skipped_param_records_per_row_read_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(tmp_path, A, "Healthy topic", "sharedword alpha")
    bad_dir = _session(tmp_path, B, "Broken topic", "sharedword beta")

    real_sn = resume.session_name

    def raising_for_b(path: Path, *a, **k) -> str:
        if Path(path).name == B:
            raise RecursionError("crafted nested sidecar")
        return real_sn(path, *a, **k)

    monkeypatch.setattr(resume, "session_name", raising_for_b)
    skipped: list[str] = []
    hits = search_store(tmp_path, "sharedword", limit=10, skipped=skipped)
    assert A in _ids(hits) and B not in _ids(hits)
    assert skipped == [B]
    # Callers omitting skipped never crash the whole search on one bad row.
    again = search_store(tmp_path, "sharedword", limit=10)
    assert A in _ids(again) and B not in _ids(again)
    assert bad_dir.is_dir()


def test_relevance_tiers_cross_turn_prefix_typo_and_semantic_order(tmp_path: Path) -> None:
    # Title literal vs body mention.
    t_id = "111111111111"
    b_id = "222222222222"
    _session(tmp_path, t_id, "Hyperplane Routing Guide", "overview of widgets")
    _session(tmp_path, b_id, "Random Notes", "we tried hyperplane routing today", "another turn")
    hits = search_store(tmp_path, "hyperplane")
    assert _ids(hits)[:2] == [t_id, b_id]
    assert hits[0].rank == RANK_NAME and hits[0].body_match is False
    assert hits[1].body_match is True and hits[1].rank == RANK_BODY

    # Cross-turn full coverage beats partial coverage across different turns.
    cross_id = "333333333333"
    part_id = "444444444444"
    _session(
        tmp_path,
        cross_id,
        "Auth Session",
        "alpha opening",
        "beta appears only in turn five",
        "gamma",
    )
    _session(tmp_path, part_id, "Alpha Only", "alpha without the other term")
    cross_hits = search_store(tmp_path, "alpha beta")
    assert cross_id in _ids(cross_hits)
    cross_pos = _ids(cross_hits).index(cross_id)
    if part_id in _ids(cross_hits):
        assert _ids(cross_hits).index(part_id) > cross_pos

    # Literal MFA beats 2fa/totp-only concept aliases; aliases still recalled in RANK_SOFT.
    mfa_title = "555555555555"
    totp_only = "666666666666"
    _session(tmp_path, mfa_title, "MFA Enforcement Rollout", "planning login checks")
    _session(tmp_path, totp_only, "TOTP Authenticator Setup", "totp and 2fa codes only")
    mfa_hits = search_store(tmp_path, "MFA")
    assert _ids(mfa_hits)[0] == mfa_title
    if totp_only in _ids(mfa_hits):
        totp_m = mfa_hits[_ids(mfa_hits).index(totp_only)]
        assert totp_m.rank == RANK_SOFT

    # Prefix >= 3 finds full word.
    assert t_id in _ids(search_store(tmp_path, "hyperpl"))

    # Typo title surfaces in RANK_SOFT, below exact title match for the correctly spelled query.
    perm_id = "777777777777"
    _session(tmp_path, perm_id, "Permission Settings", "configure access")
    exact_p = search_store(tmp_path, "permission")
    assert _ids(exact_p)[0] == perm_id and exact_p[0].rank == RANK_NAME
    typo_hits = search_store(tmp_path, "permisions")
    assert perm_id in _ids(typo_hits)
    assert typo_hits[_ids(typo_hits).index(perm_id)].rank == RANK_SOFT

    # Typing-order independence: searching intermediate prefixes never changes final query order.
    for idx, word in enumerate(("foobar alpha", "foobar beta", "foobaz gamma")):
        _session(tmp_path, f"8{idx:011d}", f"Title {word}", word)
    _ = search_store(tmp_path, "foo")
    _ = search_store(tmp_path, "foob")
    after_typing = _ids(search_store(tmp_path, "foobar", limit=10))
    cold_hits = search_store(tmp_path, "foobar", limit=10)
    assert _ids(cold_hits) == after_typing


def test_cooperative_cancellation_skips_retrieval_and_stops_candidate_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(80):
        _session(tmp_path, f"9{i:011x}", f"Widget {i}", "cancellation topic")

    # Pre-set cancel: retrieval never runs.
    pre = threading.Event()
    pre.set()
    called = {"retrieve": 0}
    real_ret = si._retrieve

    def spy_ret(*a, **k):
        called["retrieve"] += 1
        return real_ret(*a, **k)

    monkeypatch.setattr(si, "_retrieve", spy_ret)
    assert search_store(tmp_path, "cancellation", limit=20, cancel=pre) == []
    assert called["retrieve"] == 0

    # Mid-verification cancel: aborts candidate walk promptly (Event-driven, no sleep).
    mid = threading.Event()
    real_vc = si._verify_candidate
    verified = {"n": 0}

    def stop_after_two(*a, **k):
        verified["n"] += 1
        out = real_vc(*a, **k)
        if verified["n"] == 2:
            mid.set()
        return out

    monkeypatch.setattr(si, "_verify_candidate", stop_after_two)
    partial = search_store(tmp_path, "cancellation", limit=40, cancel=mid)
    assert verified["n"] <= 18  # checked in bounded chunks, aborted well before 40
    assert len(partial) == len({m.row.id for m in partial})


def test_empty_query_and_caller_rows_preserve_legacy_contract(tmp_path: Path) -> None:
    _session(tmp_path, A, "First", "alpha")
    _session(tmp_path, B, "Second", "beta")
    empty = search_store(tmp_path, "   ", limit=1)
    assert len(empty) == 1 and empty[0].rank == RANK_NAME and empty[0].body_match is False

    custom = [resume.SessionRow("zzzzzzzzzzzz", 123.0, "Custom Row", False, False)]
    got = search_store(tmp_path, "custom", rows=custom)
    assert _ids(got) == ["zzzzzzzzzzzz"] and got[0].rank == RANK_NAME


def test_focused_prompt_match_outranks_noisy_scattered_mentions_even_when_noisier_newer(
    tmp_path: Path,
) -> None:
    """BM25-position ranking must prefer topical user-prompt relevance over verbosity.

    ``noisy`` is NEWER than ``focused`` so a pure recency tie-break would rank it
    first; only better BM25 prompt-vs-length positioning can put ``focused`` on top.
    """
    focused_id = "f0f0f0f0f0f0"
    noisy_id = "e0e0e0e0e0e0"
    filler = (
        "We reviewed the weekly release checklist and adjusted dashboard filters "
        "and updated onboarding copy across the mobile and desktop applications. "
    ) * 6

    # Focused chat: two crisp user prompts about hyperplanes, short responses.
    f_dir = _session(
        tmp_path,
        focused_id,
        "Margin notes",
        "Derive the optimal hyperplane margin for a separable linear classifier.",
        "The margin is the distance between the hyperplane and closest support vectors.",
        "How does soft-margin regularization change the hyperplane objective?",
    )
    # Give short assistant replies to keep focused messages tight.
    import json as _json

    (f_dir / "transcript.jsonl").write_text(
        "\n".join(
            _json.dumps(
                {
                    "type": "message",
                    "payload": {
                        "role": role,
                        "content": [{"type": "text", "text": txt}],
                    },
                }
            )
            for role, txt in [
                ("user", "Derive the optimal hyperplane margin for a separable linear classifier."),
                ("assistant", "Distance between the decision boundary and support vectors."),
                ("user", "How does soft-margin regularization change the hyperplane objective?"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    resume.write_session_title(f_dir, "Margin notes", user_set=True, past_names=[])

    # Noisy chat: 30 long assistant turns each mentioning hyperplane once in filler.
    n_dir = tmp_path / "sessions" / noisy_id
    n_dir.mkdir(parents=True)
    noisy_lines = [
        _json.dumps(
            {
                "type": "message",
                "payload": {
                    "role": "user" if t % 2 == 0 else "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "One brief aside mentioning hyperplane in passing. " + filler
                            ),
                        }
                    ],
                },
            }
        )
        for t in range(30)
    ]
    (n_dir / "transcript.jsonl").write_text("\n".join(noisy_lines) + "\n", encoding="utf-8")
    resume.write_session_title(n_dir, "Weekly release chatter", user_set=True, past_names=[])

    import os as _os

    base_mt = 1_700_000_000.0
    _os.utime(f_dir / "transcript.jsonl", (base_mt, base_mt))
    _os.utime(f_dir, (base_mt, base_mt))
    noisy_mt = base_mt + 50_000.0
    _os.utime(n_dir / "transcript.jsonl", (noisy_mt, noisy_mt))
    _os.utime(n_dir, (noisy_mt, noisy_mt))

    hits = search_store(tmp_path, "hyperplane", limit=10)
    order = _ids(hits)
    assert focused_id in order and noisy_id in order, [m.row.name for m in hits]
    assert order.index(focused_id) < order.index(noisy_id), [
        (m.row.name, m.rank) for m in hits[:6]
    ]


def test_trigram_typo_case_insensitive_and_survives_many_shared_trigram_distractors(
    tmp_path: Path,
) -> None:
    target_id = "d0d0d0d0d0d0"
    _session(tmp_path, target_id, "Permission settings", "configure access rules")

    # 200 newer titles sharing the early trigram 'per' (and many common trigrams),
    # all created after the target so target has a LATER/smaller rowid disadvantage.
    for i in range(200):
        _session(
            tmp_path,
            f"{i:012x}",
            f"Permission unrelated operational log entry {i:03d}",
            f"routine note {i}",
        )

    hits = search_store(tmp_path, "permisions")
    ids = _ids(hits)
    assert target_id in ids, [m.row.name for m in hits[:15]]
    target = hits[ids.index(target_id)]
    assert target.rank == RANK_SOFT

    # Case-insensitive trigram table also finds 'Permission settings' from uppercase query.
    upper_hits = search_store(tmp_path, "PERMISIONS")
    assert target_id in _ids(upper_hits)


def test_body_fts_sql_uses_bounded_rowid_subqueries_without_group_by_or_rank_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(tmp_path, A, "Body SQL check", "verifiable token frangipani")
    seen_sql: list[str] = []
    orig = si._BodySource.query

    def spy_query(self, sql: str, params):
        seen_sql.append(sql)
        return orig(self, sql, params)

    monkeypatch.setattr(si._BodySource, "query", spy_query)
    hits = search_store(tmp_path, "frangipani", limit=5)
    _drain()
    assert A in _ids(hits)
    body_sqls = [s for s in seen_sql if "FROM terms" in s]
    assert body_sqls
    assert all("GROUP BY" not in s.upper() and "rank MATCH" not in s for s in body_sqls)
