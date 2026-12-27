"""Local topic evidence for one-shot conversation search.

Keep the query vocabulary shared with the full-text index. Neither index is
an authority on membership: only the caller's visible rows can become hits.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

from local_operator.resume import SessionRow, fork_haystack
from local_operator.session.search_index import TITLE_HEADROOM
from local_operator.session.session_search import (
    RANK_BODY,
    RANK_ID,
    RANK_NAME,
    RANK_SOFT,
    SessionMatch,
)

_WORD = re.compile(r"[^\W_]+")  # Unicode words; snake_case is two searchable terms.
_FILLER = frozenset(
    "a an and are as at be by can could did do does for from had has have how i in is it its me "
    "my of on or our please that the this to was we were what when where which who why will "
    "with would you your about discuss discussed discussing talk talked talking mentioned".split()
)
# Only strip the search instruction in context. 'chat search', 'session history'
# and 'find' in isolation are perfectly good subjects in a software project.
_REQUEST = re.compile(
    r"^(?:(?:can|could|would) you )?(?:please )?(?:(?:find|show|locate|remember) (?:me )?)?"
    r"(?:(?:where|which|what|when) (?:was |is |did we )?)?(?:the |our |my |that )?"
    r"(?:chat|conversation|session|thread)s? "
    r"(?:(?:(?:was|were|is|are) )?(?:about|on|where|in which|regarding|with)"
    r"|(?:did|do|have) (?:we|i|you)) "
    r"|^(?:find|show|tell) (?:me )?(?:what|where|when|how) "
)


def _fold(text: str) -> str:
    # Casefolding dotted capital I produces i + a combining dot. It must not
    # split İstanbul into the filler 'i' and a new word 'stanbul'.
    return unicodedata.normalize("NFKC", text).casefold().replace("i\u0307", "i")


def topic_words(text: str) -> list[str]:
    """One vocabulary for raw messages and queries, before request filtering."""
    return _WORD.findall(_fold(text))


def query_terms(query: str) -> tuple[str, ...]:
    """Distinct required subject words, never an empty AND for an all-filler query."""
    words = topic_words(query)
    topic = _REQUEST.sub("", " ".join(words)).split()
    content = [word for word in topic if word not in _FILLER]
    return tuple(dict.fromkeys(content or words))


_IRREGULAR = {
    "analysis": "analyses",
    "child": "children",
    "criterion": "criteria",
    "diagnosis": "diagnoses",
    "index": "indices",
    "matrix": "matrices",
    "mouse": "mice",
    "person": "people",
    "shelf": "shelves",
    "thesis": "theses",
}
_SINGULAR = {plural: singular for singular, plural in _IRREGULAR.items()}


def _plural(word: str) -> str:
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


# Don't infer a plural from iOS, news or HTTPS. For short stems, admit known
# everyday software nouns rather than guessing whether an acronym ends in S.
_SHORT_PLURALS = frozenset("apps bugs docs jobs keys logs tabs tags".split())
_VOWEL = re.compile("[aeiou]")


def literal_s(word: str) -> bool:
    return word.endswith("s") and (
        (len(word) <= 4 and word not in _SHORT_PLURALS) or not _VOWEL.search(word)
    )


def word_forms(term: str) -> set[str]:
    """Expand whole English words, not arbitrary suffix stems or identifiers."""
    if not (term.isascii() and term.isalpha()) or len(term) < 3 or literal_s(term):
        return {term}
    if term in _SINGULAR:
        singular = _SINGULAR[term]
    elif term.endswith("ies") and len(term) > 3 and term[-4] not in "aeiou":
        singular = term[:-3] + "y"
    elif term.endswith(("sses", "xes", "zes", "ches", "shes", "tuses", "buses", "aliases")):
        singular = term[:-2]
    elif term.endswith("s") and not term.endswith(("ss", "us", "is", "as", "news")):
        singular = term[:-1]
    else:
        singular = term
    forms = {term, singular, _IRREGULAR.get(singular, singular)}
    plural = _plural(singular)
    if not literal_s(plural):
        forms.add(plural)
    # The reverse of -ies isn't unique: policy/policies but movie/movies.
    if term.endswith("ies"):
        forms.add(term[:-1])
    return forms


# Deliberately narrow equivalences, not bag-of-words OR. E.g. a search for
# 'k8s settings' still requires both the platform and the configuration topic.
# Every alias must be ONE token under ``topic_words`` (``[^\W_]+``): hyphenated
# spellings like 'multi-factor' split into two required words ('multi', 'factor')
# and would narrow rather than broaden recall. Store-search concept recall uses
# these groups only as a SECONDARY tier strictly below literal/inflection hits,
# so an exact 'mfa' match always outranks a 'totp'-only chat.
_RELATED = {
    key: group
    for group in (
        ("auth", "authentication", "login", "signin"),
        ("bug", "defect"),
        ("config", "configuration", "setting", "preference"),
        ("db", "database"),
        ("deploy", "deployment", "deploying"),
        ("doc", "documentation"),
        ("hotkey", "shortcut"),
        ("i18n", "l10n", "localization", "internationalization"),
        ("k8s", "kubernetes"),
        ("latency", "performance", "slow", "speed"),
        ("mfa", "2fa", "totp"),
        ("repo", "repository"),
        ("ui", "interface"),
    )
    for key in group
}


class _Field(IntEnum):
    BODY = 1
    OPENING = 2  # past names and the beginning of the opening message
    TITLE = 3


class _Quality(IntEnum):
    TYPO = 1
    RELATED = 2
    PREFIX = 3
    INFLECTION = 4
    WORD = 5


@dataclass(slots=True)
class _Document:
    name: str
    digest: str
    title: str
    body: str
    words: set[str]


# (best field, best match in that field), one vote per distinct query term.
_Evidence = tuple[_Field, _Quality]


def _edit(term: str, word: str) -> int:
    """Recognize exactly one edit, preferring a swap over an accidental deletion.

    A transposition explains every typed letter. If there is one, 'stauts'
    should not also be expanded to the far more ambiguous 'stats'.
    """
    if len(word) < 4 or abs(len(word) - len(term)) > 1 or term == word:
        return 0
    i = 0
    while i < min(len(term), len(word)) and term[i] == word[i]:
        i += 1
    if len(term) != len(word):
        longer, shorter = (word, term) if len(word) > len(term) else (term, word)
        if longer[i + 1 :] != shorter[i:]:
            return 0
        # A dropped/doubled letter is less ambiguous than any one insertion.
        return 2 if i and longer[i] == longer[i - 1] else 1
    if term[i : i + 2][::-1] == word[i : i + 2] and term[i + 2 :] == word[i + 2 :]:
        return 3
    # A single changed letter in a four-letter word is all too often another
    # everyday word (file / fine); adjacent-key swaps still work at this size.
    return int(len(term) > 4 and term[i + 1 :] == word[i + 1 :])


class _Index:
    """Incremental in-memory postings, bounded by the last visible population.

    Reuse requires *both* input strings to agree, not just the id or the
    identity of a dictionary. Thus two stores can even have the same ids and
    timestamps without sharing an answer. Sync and consult under the same lock.
    """

    def __init__(self) -> None:
        self.docs: dict[str, _Document] = {}
        self.postings: dict[str, dict[str, _Field]] = {}
        self.starts: dict[str, set[str]] = {}
        self.ends: dict[str, set[str]] = {}

    def _drop(self, sid: str) -> None:
        for word in self.docs.pop(sid).words:
            del self.postings[word][sid]
            if not self.postings[word]:
                del self.postings[word]
                for buckets, key in ((self.starts, word[:2]), (self.ends, word[-2:])):
                    bucket = buckets[key]
                    assert word in bucket  # each posting owns both prefix and suffix entries
                    bucket.discard(word)
                    if not bucket:
                        del buckets[key]

    def sync(self, rows: Sequence[SessionRow], digests: dict[str, str]) -> None:
        for sid in self.docs.keys() - {row.id for row in rows}:
            self._drop(sid)
        for row in rows:
            sid = row.id
            name = fork_haystack(row)
            digest = digests.get(sid, "")
            old = self.docs.get(sid)
            if old is not None:
                if old.name == name and old.digest == digest:
                    continue
                self._drop(sid)
            title = _fold(name)
            body = _fold(digest)
            fields = dict.fromkeys(_WORD.findall(body), _Field.BODY)
            # Only boost complete words. Slicing an opening mid-token must not
            # create a new term that never occurred in the transcript.
            for match in _WORD.finditer(body):
                if match.start() >= TITLE_HEADROOM:
                    break
                fields[match[0]] = _Field.OPENING
            fields.update(dict.fromkeys(_WORD.findall(title), _Field.TITLE))
            self.docs[sid] = _Document(name, digest, title, body, set(fields))
            for word, field in fields.items():
                if word not in self.postings:
                    self.postings[word] = {}
                    self.starts.setdefault(word[:2], set()).add(word)
                    self.ends.setdefault(word[-2:], set()).add(word)
                self.postings[word][sid] = field

    def _corrections(self, term: str, *, confident_only: bool) -> set[str]:
        if len(term) < 4 or not term.isalpha() or literal_s(term):
            return set()
        # A single edit preserves the first OR last two letters. The sole
        # exception is swapping the middle pair of a four-letter word.
        candidates = set(self.starts.get(term[:2], ()))
        candidates.update(self.ends.get(term[-2:], ()))
        if len(term) == 4:
            middle_swap = term[0] + term[2] + term[1] + term[3]
            if middle_swap in self.postings:
                candidates.add(middle_swap)
        best = 2 if confident_only else 1
        edits: set[str] = set()
        for word in candidates:
            confidence = _edit(term, word)
            if confidence > best:
                edits.clear()
                best = confidence
            if confidence == best:
                edits.add(word)
        return edits

    def evidence(self, term: str) -> dict[str, _Evidence]:
        found: dict[str, _Evidence] = {}

        def add(word: str, quality: _Quality, *, title_only: bool = False) -> None:
            for sid, field in self.postings.get(word, {}).items():
                if title_only and field != _Field.TITLE:
                    continue
                if sid not in found or found[sid] < (field, quality):
                    found[sid] = field, quality

        forms = word_forms(term)
        for word in forms:
            add(word, _Quality.WORD if word == term else _Quality.INFLECTION)
        # Acronyms such as 'ui' must not grab 'uint', nor 'db' every 'debug'
        # identifier. Exact substring evidence is considered independently.
        if len(term) > 2:
            for word in self.starts.get(term[:2], ()):
                if word.startswith(term) and word not in forms:
                    add(word, _Quality.PREFIX)
        for word in forms:
            for alias in _RELATED.get(word, ()):
                if alias not in forms:
                    for variant in word_forms(alias):
                        add(variant, _Quality.RELATED)
        # A literal typo in an unrelated digest must not hide the intended
        # title. But only correct to a *title* when there is other evidence;
        # otherwise a common query starts dragging in unrelated bodies.
        if not any(
            field == _Field.TITLE and kind >= _Quality.PREFIX for field, kind in found.values()
        ):
            title_only = bool(found)
            corrections = self._corrections(term, confident_only=title_only)
            if not corrections:
                # A dropped letter and number can both differ (permisions →
                # permission). Do not turn an already resolved swap into a
                # second guess by correcting an invented singular as well.
                for form in forms:
                    if len(form) < len(term):
                        corrections.update(self._corrections(form, confident_only=title_only))
            for correction in corrections:
                for variant in word_forms(correction):
                    add(variant, _Quality.TYPO, title_only=title_only)
        return found


_INDEX = _Index()
_LOCK = threading.Lock()


def ranked_matches(
    rows: Sequence[SessionRow],
    query: str,
    digests: dict[str, str],
    deep: dict[str, float],
    extra: set[str],
) -> list[SessionMatch]:
    """Rank without any filesystem work, preserving input order on an exact tie."""
    needle = _fold(query.strip())
    terms = query_terms(query)
    phrase = " ".join(terms)
    with _LOCK:
        _INDEX.sync(rows, digests)
        postings = [_INDEX.evidence(term) for term in terms]
        hits: list[tuple[tuple[int, ...], float, SessionMatch]] = []
        for row in rows:
            sid = row.id
            doc = _INDEX.docs[sid]
            name_hit = needle in doc.title
            id_hit = needle in row.id.casefold()
            body_hit = needle in doc.body
            late = deep.get(sid, 0.0)
            evidence = [p[sid] for p in postings if sid in p]
            complete = bool(terms) and len(evidence) == len(terms)
            if not (name_hit or id_hit or body_hit or complete or late or sid in extra):
                continue

            titles = sum(field == _Field.TITLE for field, _ in evidence)
            in_title = complete and titles == len(terms)
            quality = min((kind for _, kind in evidence), default=0)
            named = in_title and quality >= _Quality.INFLECTION
            if name_hit or named:
                rank = RANK_NAME
            elif id_hit:
                rank = RANK_ID
            elif body_hit:
                rank = RANK_BODY
            else:
                rank = RANK_SOFT

            # A literal name/id and a whole-word title variant are decisive.
            # Don't let a frequent incidental body mention or a long transcript
            # break their recency tie, even as later turns finish indexing.
            if doc.title == needle:
                key = (9,)
            elif named:
                key = (8, int(name_hit), int(phrase in doc.title), quality)
            elif name_hit:
                key = (7, int(in_title))
            elif id_hit:
                key = (6,)
            elif in_title:
                key = (5, quality)
            else:
                # A phrase or the topic concentrated in past names / opener
                # beats unrelated terms scattered through 4k of head text.
                together = len(terms) > 1 and (body_hit or phrase in doc.body)
                opening = complete and all(field >= _Field.OPENING for field, _ in evidence)
                # The deep index reserves (1, 2) for adjacent terms within a
                # single message. A later phrase is still a phrase; don't bury
                # it under scattered digest words just because they came first.
                if together or late > 1:
                    key = (4, titles, int(opening), int(body_hit))
                elif opening or (titles and complete):
                    key = (3, titles, int(opening), quality)
                elif late:
                    key = (2,)
                else:
                    key = (1, int(body_hit), quality)
            match = SessionMatch(row, rank, rank >= RANK_BODY)
            hits.append((key, late if key[0] < 5 else 0.0, match))
    hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [match for _, _, match in hits]
