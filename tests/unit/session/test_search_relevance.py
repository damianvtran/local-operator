"""One-shot relevance is a property of the current visible corpus, not typing history."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from local_operator.resume import SessionRow
from local_operator.session.search_relevance import query_terms, word_forms
from local_operator.session.session_search import (
    RANK_BODY,
    RANK_NAME,
    RANK_SOFT,
    search_rows,
)


def _rows(*titles: str) -> list[SessionRow]:
    return [SessionRow(f"{i:012x}", len(titles) - i, title) for i, title in enumerate(titles)]


@pytest.mark.parametrize(
    ("singular", "plural"),
    [
        ("icon", "icons"),
        ("profile", "profiles"),
        ("history", "histories"),
        ("policy", "policies"),
        ("key", "keys"),
        ("status", "statuses"),
        ("class", "classes"),
        ("box", "boxes"),
        ("switch", "switches"),
        ("brush", "brushes"),
        ("index", "indices"),
        ("person", "people"),
    ],
)
def test_number_variants_survive_many_precise_hits_and_beat_body(singular: str, plural: str):
    for query, alternate in [(singular, plural), (plural, singular)]:
        rows = _rows(
            "Other", f"Review {query}", f"New {query}", f"Edit {query}", f"Old {alternate}"
        )
        digests = {rows[0].id: f"One mention of {query}"}
        result = search_rows(rows, query, digests=digests, deep={rows[0].id: 0.99})
        assert [hit.row for hit in result] == [*rows[1:], rows[0]]
        assert all(hit.rank == RANK_NAME and not hit.body_match for hit in result[:4])
        assert result[-1].rank == RANK_BODY and result[-1].body_match
        assert search_rows(rows, query, digests=digests, limit=4) == result[:4]


def test_a_swap_is_not_an_excuse_to_search_for_unrelated_words():
    rows = _rows("Stats", "Stash", "States", "Starts", "Checks", "Status summary", "Status notes")
    digests = {row.id: "stats, state, stash, stat, starts and statutes" for row in rows}
    for query in ("stauts", "sattus"):
        result = search_rows(rows, query, digests=digests)
        assert [hit.row for hit in result] == rows[-2:]
        assert all(hit.rank == RANK_SOFT and hit.body_match for hit in result)
    # A literal typo buried in a digest shouldn't switch off corrections.
    digests[rows[2].id] += " stauts"
    result = search_rows(rows, "stauts", digests=digests)
    assert [hit.row for hit in result] == [*rows[-2:], rows[2]]


def test_misspellings_preserve_number_and_short_words_stay_precise():
    rows = _rows("Permission prompt", "Desktop permissions", "UI", "A file", "Fine")
    assert [hit.row for hit in search_rows(rows, "permisions")] == rows[:2]
    assert [hit.row for hit in search_rows(rows, "file")] == [rows[3]]
    assert search_rows(rows, "ux") == []
    # Don't turn a real body hit into a guess for another word in a title.
    rows = _rows("Logic", "Access")
    hits = search_rows(rows, "login", digests={rows[1].id: "login failed"})
    assert [hit.row for hit in hits] == [rows[1]]


def test_whole_name_terms_beat_substrings_even_with_a_prefix_or_hashtag():
    rows = _rows("Silicon wafers", "Iconography", "Tray icons", "Icon")
    assert [hit.row for hit in search_rows(rows, "icon")] == rows[::-1]
    assert [hit.row for hit in search_rows(rows, "#icon")] == [rows[3], rows[2], rows[1]]
    assert [hit.row for hit in search_rows(rows, "tray ico")] == [rows[2]]


def test_meaningful_terms_cross_fields_without_becoming_an_or_query():
    rows = _rows("Profile editor", "Kubernetes gateway", "Database settings", "Kubernetes config")
    digests = {rows[1].id: "We changed the settings here"}
    for query in (
        "k8s settings",
        "settings kubernetes",
        "where was the chat about kubernetes settings?",
        "what did we discuss about Kubernetes preferences?",
    ):
        result = search_rows(rows, query, digests=digests)
        assert [hit.row for hit in result] == [rows[3], rows[1]]
        assert result[1].body_match


def test_request_auxiliaries_after_the_noun_are_not_part_of_the_topic():
    rows = _rows("File attachment", "Chat search", "Search")
    for query in (
        "which conversation was about file attachments",
        "which chat was about file attachments",
        "what chat did we discuss file attachments in?",
    ):
        assert [hit.row for hit in search_rows(rows, query)] == [rows[0]]
    assert query_terms("chat search") == ("chat", "search")
    assert [hit.row for hit in search_rows(rows, "chat search")] == [rows[1]]


def test_short_acronyms_are_not_treated_as_plurals():
    rows = _rows("Async IO", "Mobile", "New", "HTTP")
    for query in ("iOS", "news", "HTTPS"):
        assert word_forms(query.lower()) == {query.lower()}
        assert not search_rows(rows, query)
        result = search_rows(rows, query, digests={rows[1].id: "iOS news HTTPS"})
        assert [hit.row for hit in result] == [rows[1]]


def test_canonical_unicode_and_casefolding_work_in_titles_and_body():
    rows = _rows("Straße", "Café révision", "Menu", "東京 設定")
    digests = {rows[2].id: "МЕНЮ к настройкам"}
    for query, index in [("STRASSE", 0), ("révision cafe\u0301", 1), ("меню", 2), ("設定 東京", 3)]:
        assert [hit.row for hit in search_rows(rows, query, digests=digests)] == [rows[index]]


def test_phrase_evidence_in_later_turns_beats_scattered_terms_but_not_a_title():
    rows = _rows("Loose", "Weak", "Strong", "Phrase", "Opening", "Menu bar design")
    digests = {
        rows[0].id: "I opened a menu then looked for something at a bar",
        rows[4].id: "Old title: Menu bar settings",
    }
    deep = {rows[1].id: 0.4, rows[2].id: 0.9, rows[3].id: 1.8, "hidden": 1.9}
    result = search_rows(rows, "menu bar", digests=digests, deep=deep)
    assert [hit.row for hit in result] == [rows[i] for i in [5, 4, 3, 0, 2, 1]]
    assert [(hit.rank, hit.body_match) for hit in result[2:3]] == [(RANK_SOFT, True)]


def test_same_ids_reused_across_roots_and_mutated_digests_never_leak():
    def search(index: int) -> list[str]:
        rows = _rows("First", "Second")
        digests = {rows[index].id: "migration histories"}
        first = [hit.row.name for hit in search_rows(rows, "migration history", digests=digests)]
        digests[rows[index].id] = "erased"
        assert not search_rows(rows, "migration history", digests=digests)
        return first

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(search, [0, 1] * 8)) == [["First"], ["Second"]] * 8
    rows = _rows("First", "Second")
    assert search_rows(rows[:1], "second", deep={rows[1].id: 0.95}) == []


def test_relevance_index_stores_untracked_tuples_and_idle_expires() -> None:
    """_Index stores flat GC-untracked tuples (no inner dicts/sets) and expires when idle."""
    import gc

    from local_operator.session import search_relevance as sr

    rows = _rows("Kubernetes gateway", "Database migration", "Telemetry pipeline")
    digests = {
        rows[0].id: "cluster ingress policy settings",
        rows[1].id: "postgres schema upgrade rollback",
        rows[2].id: "metrics latency tracing collector",
    }
    hits = search_rows(rows, "postgres rollback", digests=digests)
    assert [hit.row for hit in hits] == [rows[1]]

    gc.collect()
    with sr._LOCK:
        assert sr._INDEX.docs
        for doc in sr._INDEX.docs.values():
            assert isinstance(doc.words, tuple)
            assert not gc.is_tracked(doc.words)
        for posting in sr._INDEX.postings.values():
            assert isinstance(posting, tuple)
            assert not gc.is_tracked(posting)
        for bucket in sr._INDEX.starts.values():
            assert isinstance(bucket, tuple)
            assert not gc.is_tracked(bucket)
        for bucket in sr._INDEX.ends.values():
            assert isinstance(bucket, tuple)
            assert not gc.is_tracked(bucket)

    assert sr.clear_if_idle(now=sr._LAST_USED + sr._IDLE_TTL_S + 1.0) is True
    assert not sr._INDEX.docs and not sr._INDEX.postings
