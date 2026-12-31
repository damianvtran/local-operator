"""FTS5-first ``search_store`` engine contracts: budgets, live visibility, relevance, cancel."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from local_operator import resume
from local_operator.session import _search_dirty, archived, deep_search
from local_operator.session import search_store_index as si
from local_operator.session import side_conversations, temporary
from local_operator.session.errors import SessionStoreUnavailable
from local_operator.session.session_search import (
    RANK_BODY,
    RANK_NAME,
    RANK_SOFT,
    search_store,
)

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
    """Legacy contract: skipped=None raises per-row faults; a list collects them."""
    _session(tmp_path, A, "Healthy topic", "sharedword alpha")
    bad_dir = _session(tmp_path, B, "Broken topic", "sharedword beta")
    assert A in _ids(search_store(tmp_path, "sharedword", limit=10))

    real_build = si._build_record

    def raising_for_b(sessions_dir_str, sid, dir_st, **kwargs):
        if sid == B:
            raise RuntimeError("injected per-row read fault on new index path")
        return real_build(sessions_dir_str, sid, dir_st, **kwargs)

    monkeypatch.setattr(si, "_build_record", raising_for_b)

    # Negative control: dirty registry routes B into foreground sync _build_record;
    # with skipped omitted (None) the per-row exception MUST reach the caller.
    _search_dirty.note_session(bad_dir)
    with pytest.raises(RuntimeError, match="injected per-row read fault"):
        search_store(tmp_path, "sharedword", limit=10)
    assert not _search_dirty.peek_dirty(tmp_path)

    # Positive collection case: skipped=[] records B and still returns healthy A.
    _search_dirty.note_session(bad_dir)
    skipped: list[str] = []
    hits = search_store(tmp_path, "sharedword", limit=10, skipped=skipped)
    assert A in _ids(hits) and B not in _ids(hits)
    assert B in skipped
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
                            "text": ("One brief aside mentioning hyperplane in passing. " + filler),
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
    assert order.index(focused_id) < order.index(noisy_id), [(m.row.name, m.rank) for m in hits[:6]]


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
    # Warm and drain the background body FTS index before spying so `_BodySource.db` is open.
    search_store(tmp_path, "frangipani", limit=5)
    _drain()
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


def _epoch_store(root: Path, count: int, *, filler_turns: int = 2) -> list[str]:
    """Build a production-shaped store (>=256 dirs + run/session_list_epoch)."""
    from local_operator.session.list_signal import session_list_epoch_path

    ep = session_list_epoch_path(root)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text("1", encoding="utf-8")
    sids = []
    base = 1_600_000_000.0
    for i in range(count):
        sid = f"{i:012d}"
        sids.append(sid)
        turns = [f"conversation number {i} opener"] + [
            f"filler body line {j} for session {i}" for j in range(filler_turns)
        ]
        d = _session(root, sid, f"Conversation number {i}", *turns)
        st = (d / "transcript.jsonl").stat()
        os.utime(d / "transcript.jsonl", (base + i, base + i))
        assert os.stat(d / "transcript.jsonl").st_ino == st.st_ino
    return sids


def test_foreground_never_waits_on_index_run_lock_and_enters_foreground_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sids = _epoch_store(tmp_path, 305)
    assert search_store(tmp_path, "Conversation number 7")
    si.drain()

    calls = {"index_now": 0, "fg_searches_positive": 0}

    def forbid_index_now(*a, **k):
        calls["index_now"] += 1
        raise AssertionError("foreground called index_sources_now")

    real_ret = si._retrieve

    def spy_ret(*a, **k):
        if deep_search._searches > 0:
            calls["fg_searches_positive"] += 1
        return real_ret(*a, **k)

    monkeypatch.setattr(deep_search, "index_sources_now", forbid_index_now)
    monkeypatch.setattr(si, "_retrieve", spy_ret)

    # Hold the global deep_search writer lock for the ENTIRE foreground query:
    # search_store must still finish promptly without touching it.
    deep_search._index_run_lock.acquire()
    done = threading.Event()
    out: list[object] = []
    err: list[BaseException] = []

    def run() -> None:
        try:
            out.extend(search_store(tmp_path, "Conversation number 12", limit=10))
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=run, daemon=True)
    try:
        t.start()
        finished = done.wait(timeout=5.0)
    finally:
        deep_search._index_run_lock.release()
    t.join(timeout=5.0)
    assert finished and not t.is_alive(), "foreground search blocked on _index_run_lock"
    assert not err, err
    assert sids[12] in _ids(out)
    assert calls["index_now"] == 0
    assert calls["fg_searches_positive"] >= 1


def test_foreground_internal_lock_waits_are_cancel_interruptible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _epoch_store(tmp_path, 260)
    assert search_store(tmp_path, "Conversation number 3")
    si.drain()

    sync_lock = si._lock_for(si._SYNC_LOCKS, str(tmp_path))
    entered_acquire = threading.Event()
    real_acq = si._acquire_cancellable

    def spy_acq(lock, cancel):
        if lock is sync_lock:
            entered_acquire.set()
        return real_acq(lock, cancel)

    monkeypatch.setattr(si, "_acquire_cancellable", spy_acq)
    cancel = threading.Event()
    done = threading.Event()
    finished_ok: list[bool] = []

    def run() -> None:
        try:
            search_store(tmp_path, "Conversation number 4", limit=10, cancel=cancel)
            finished_ok.append(True)
        finally:
            done.set()

    sync_lock.acquire()
    try:
        t = threading.Thread(target=run, daemon=True)
        t.start()
        assert entered_acquire.wait(timeout=5.0), "worker never reached sync lock acquire"
        cancel.set()
        assert done.wait(timeout=5.0), "cancel.set() did not interrupt foreground lock wait"
    finally:
        sync_lock.release()
    t.join(timeout=5.0)
    assert not t.is_alive() and finished_ok == [True]


def test_m2_appended_active_sessions_keep_body_search_with_stale_meta_size(
    tmp_path: Path,
) -> None:
    """Appends must never make previously matching committed body turns vanish.

    Uses a real ``Transcript`` journal, pre-indexed into ``terms`` before cold
    sidecar sync (so ``session_head`` is empty for it just like pre-covered
    production sessions), and advances ``deep_search``'s ``sources.size`` ahead
    of sidecar ``session_meta.tr_size`` to reproduce the exact race.
    """
    from local_operator.harness.types import TextContent
    from local_operator.session.list_signal import session_list_epoch_path
    from local_operator.session.transcript import Message, Transcript

    ep = session_list_epoch_path(tmp_path)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text("1", encoding="utf-8")

    target_id = "d" * 12
    d = _session(tmp_path, target_id, "Deep quartz journal", "seed")
    (d / "transcript.jsonl").unlink()

    async def _write_msgs(texts: list[str]) -> None:
        t = Transcript(d)
        try:
            for txt in texts:
                await t.append_message(Message(role="user", content=[TextContent(text=txt)]))
        finally:
            t.close()

    filler = ("Ordinary planning text without the keyword. " * 6).strip()
    texts = (
        ["opening planning note"]
        + [f"{filler} {i}" for i in range(130)]
        + ["deepquartzstone discovery details"]
    )
    asyncio.run(_write_msgs(texts))
    tr_path = d / "transcript.jsonl"
    assert tr_path.exists() and tr_path.stat().st_size > 40_000

    def index_now() -> None:
        st = tr_path.stat()
        deep_search.index_sources_now(
            tmp_path,
            {target_id: (tr_path, None, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))},
        )

    index_now()
    assert target_id in _ids(search_store(tmp_path, "deepquartzstone", limit=10))

    # Append #1: deep_search indexes append; sidecar session_meta.tr_size lags.
    asyncio.run(_write_msgs(["another follow-up note"]))
    index_now()
    assert target_id in _ids(
        search_store(tmp_path, "deepquartzstone", limit=10)
    ), "original deep term disappeared after append indexed"

    # Append #2: brand-new term past head digest becomes searchable once indexed.
    asyncio.run(_write_msgs(["a brand new zephyrtide mention at the end"]))
    index_now()
    assert target_id in _ids(search_store(tmp_path, "zephyrtide", limit=10))
    assert target_id in _ids(search_store(tmp_path, "deepquartzstone", limit=10))


def test_m3_rename_and_rapid_renames_on_300_store_with_epoch_no_sleeps(
    tmp_path: Path,
) -> None:
    from local_operator.session.list_signal import session_list_epoch_path

    sids = _epoch_store(tmp_path, 305)
    assert search_store(tmp_path, "Conversation number 0")
    si.drain()
    sid0 = sids[0]  # oldest mtime, outside any recent top-96/top-256 window
    d0 = tmp_path / "sessions" / sid0

    # 1. Rename outside top-96 mtime via canonical writer.
    resume.write_session_title(d0, "ZebraQuokkaQuantum", user_set=True, past_names=[])
    hits = search_store(tmp_path, "ZebraQuokkaQuantum", limit=10)
    assert sid0 in _ids(hits), [m.row.name for m in hits[:10]]
    top = hits[_ids(hits).index(sid0)]
    assert top.row.name == "ZebraQuokkaQuantum" and top.rank == RANK_NAME

    old_hits = search_store(tmp_path, "Conversation number 0", limit=10)
    assert sid0 not in [m.row.id for m in old_hits if m.rank == RANK_NAME]
    assert sid0 not in _ids(old_hits)

    # 2. Two rapid renames within the old 2s throttle window: latest wins at once.
    resume.write_session_title(d0, "RapidOneTitle", user_set=True, past_names=[])
    ep = session_list_epoch_path(tmp_path)
    os.utime(ep, None)
    resume.write_session_title(d0, "RapidTwoTitle", user_set=True, past_names=[])
    hits2 = search_store(tmp_path, "RapidTwoTitle", limit=10)
    assert sid0 in _ids(hits2)
    assert hits2[_ids(hits2).index(sid0)].row.name == "RapidTwoTitle"
    assert sid0 not in [
        m.row.id for m in search_store(tmp_path, "RapidOneTitle", limit=10) if m.rank == RANK_NAME
    ]
    si.drain()
    assert sid0 in _ids(search_store(tmp_path, "RapidTwoTitle", limit=10))


def test_m3_same_dirty_sync_path_on_small_and_large_stores(tmp_path: Path) -> None:
    small = tmp_path / "small"
    large = tmp_path / "large"
    small_sids = _epoch_store(small, 24)
    large_sids = _epoch_store(large, 305)
    for root, sids in ((small, small_sids), (large, large_sids)):
        assert search_store(root, "Conversation number 5")
        si.drain()
        d5 = root / "sessions" / sids[5]
        resume.write_session_title(d5, "UniformQuasarLabel", user_set=True, past_names=[])
        hits = search_store(root, "UniformQuasarLabel", limit=10)
        assert sids[5] in _ids(hits)
        assert hits[_ids(hits).index(sids[5])].row.name == "UniformQuasarLabel"
        # Title unlink reverts to transcript opener without stale name tier hits.
        (d5 / "title.json").unlink()
        hits_unlink = search_store(root, "UniformQuasarLabel", limit=10)
        assert sids[5] not in [m.row.id for m in hits_unlink if m.rank == RANK_NAME]


def test_m4_atomic_replace_never_serves_stale_head_and_finds_new_term_query_one(
    tmp_path: Path,
) -> None:
    """Old session_head terms never survive an atomic transcript replace on query 1."""
    from local_operator.session.list_signal import touch_session_list_for_session

    _epoch_store(tmp_path, 301)
    bid = B
    bd = _session(tmp_path, bid, "Research log", "opening amberlynx discussion")
    assert bid in _ids(search_store(tmp_path, "amberlynx", limit=10))
    si.drain()
    assert bid in _ids(search_store(tmp_path, "amberlynx", limit=10))

    # Pure unhooked filesystem replace: stale head must NOT be served on query 1.
    tmp1 = bd / "transcript.new1"
    tmp1.write_text(
        json.dumps(
            {
                "type": "message",
                "payload": {
                    "role": "user",
                    "content": [{"type": "text", "text": "totally different copperpine subject"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp1, bd / "transcript.jsonl")
    assert bid not in _ids(search_store(tmp_path, "amberlynx", limit=10))

    # Real list-doorbell signal (as harness compaction emits): new term works on query 1.
    tmp2 = bd / "transcript.new2"
    tmp2.write_text(
        json.dumps(
            {
                "type": "message",
                "payload": {
                    "role": "user",
                    "content": [{"type": "text", "text": "fresh saffronmelon study notes"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp2, bd / "transcript.jsonl")
    touch_session_list_for_session(bd)
    hits2 = search_store(tmp_path, "saffronmelon", limit=10)
    assert bid in _ids(hits2), [m.row.name for m in hits2]
    assert bid not in _ids(search_store(tmp_path, "amberlynx", limit=10))


def test_m5_born_hidden_promoted_deep_body_indexed_and_found_without_sleeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    sids = _epoch_store(tmp_path, 300)
    hidden_sid = sids[0]  # oldest mtime: rank #300, outside all recency windows
    d = tmp_path / "sessions" / hidden_sid
    resume.mark_session_origin(d, resume.ORIGIN_SUBAGENT)

    # Deep turn past 32KB head and 4KB digest (~57KB byte offset).
    big_filler = "routine subagent log output without the keyword here " * 20
    lines = []
    for i in range(45):
        lines.append(
            json.dumps(
                {
                    "type": "message",
                    "payload": {
                        "role": "user" if i % 2 == 0 else "assistant",
                        "content": [{"type": "text", "text": f"{big_filler} {i}"}],
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "obsidianquartz appears only deep"}],
                },
            }
        )
    )
    (d / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert (d / "transcript.jsonl").stat().st_size > 32_768

    assert search_store(tmp_path, "obsidianquartz", limit=10) == []

    # Unlink origin marker directly on disk (no Python writer hook) then trigger
    # search + drainable maintenance/deep_search workers. Zero sleeps.
    (d / "origin.json").unlink()
    search_store(tmp_path, "obsidianquartz", limit=10)  # non-blocking schedule
    si.drain()
    si.drain()
    hits = search_store(tmp_path, "obsidianquartz", limit=10)
    assert hidden_sid in _ids(hits), [m.row.name for m in hits]
    assert hidden_sid in _ids(search_store(tmp_path, "obsidianquartz", limit=10))


def test_minor_fd_no_growth_over_200_warm_queries_across_stores(tmp_path: Path) -> None:
    roots = []
    for k in range(3):
        r = tmp_path / f"store{k}"
        _session(r, A, f"Alpha topic {k}", "commonpoolword alpha")
        roots.append(r)
    for r in roots:
        assert search_store(r, "commonpoolword")
    si.drain()
    for r in roots:
        search_store(r, "commonpoolword")

    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    before = len(os.listdir(fd_dir))
    for _ in range(200):
        for r in roots:
            assert search_store(r, "commonpoolword")
    after = len(os.listdir(fd_dir))
    assert after <= before + 4, f"FD count grew across 600 warm searches: {before} -> {after}"


def test_minor_corrupt_sidecar_self_heals_and_symlink_foreign_db_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import session_search

    _session(tmp_path, A, "Heal target", "uniquehealword in body")
    assert A in _ids(search_store(tmp_path, "uniquehealword"))
    si.drain()

    side_path = si._sidecar_path(tmp_path).absolute()
    side_path.write_bytes(b"this is not a sqlite database at all" * 200)

    real_recent = session_search.recent_session_rows
    recent_calls = {"n": 0}

    def spy_recent(*a, **k):
        recent_calls["n"] += 1
        return real_recent(*a, **k)

    monkeypatch.setattr(session_search, "recent_session_rows", spy_recent)
    healed = search_store(tmp_path, "uniquehealword")
    assert A in _ids(healed)
    assert recent_calls["n"] == 0, "corrupt sidecar fell back to legacy store scan"
    assert A in _ids(search_store(tmp_path, "uniquehealword"))
    monkeypatch.setattr(session_search, "recent_session_rows", real_recent)

    # Symlinked sidecar pointing at a foreign DB must never be unlinked or modified.
    foreign = tmp_path / "foreign.db"
    foreign_bytes = b"FOREIGN-DO-NOT-TOUCH" * 50
    foreign.write_bytes(foreign_bytes)
    side_path.unlink()
    side_path.symlink_to(foreign)
    out = search_store(tmp_path, "uniquehealword")
    assert A in _ids(out)  # safe legacy fallback on refused symlink
    assert foreign.read_bytes() == foreign_bytes
    assert side_path.is_symlink()


def test_minor_long_queries_over_max_terms_not_labeled_literal_body(
    tmp_path: Path,
) -> None:
    words8 = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    extra2 = ["kappa", "lambda"]
    _session(tmp_path, A, "Eight words only", " ".join(words8) + " commonlongprefix")
    hits = search_store(tmp_path, " ".join(words8 + extra2), limit=10)
    assert all(m.rank != RANK_BODY for m in hits if m.row.id == A), [
        (m.row.name, m.rank) for m in hits
    ]


def test_minor_three_char_prefix_recalls_body_prefix_in_soft_tier(
    tmp_path: Path,
) -> None:
    exact_id = "e" * 12
    soft_id = "f" * 12
    _session(tmp_path, exact_id, "Hyperplane geometry", "exact title match")
    _session(
        tmp_path,
        soft_id,
        "Unrelated notebook",
        "opening chatter",
        "later turn discusses hyperplane optimization details",
    )
    hits = search_store(tmp_path, "hyp", limit=10)
    ids = _ids(hits)
    assert soft_id in ids, [m.row.name for m in hits]
    soft = hits[ids.index(soft_id)]
    assert soft.rank == RANK_SOFT
    assert exact_id in ids
    exact = hits[ids.index(exact_id)]
    assert exact.rank == RANK_NAME
    assert ids.index(exact_id) < ids.index(soft_id)
