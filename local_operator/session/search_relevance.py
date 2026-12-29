"""Local topic evidence for one-shot conversation search.

Keep the query vocabulary shared with the full-text index. Neither index is
an authority on membership: only the caller's visible rows can become hits.
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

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
    # Stored as an untracked tuple (not a GC-tracked set) so retained search
    # state does not add thousands of containers to cyclic-GC traversal.
    words: tuple[str, ...]


# (best field int, best match in that field), one vote per distinct query term.
_Evidence = tuple[int, _Quality]

# Plain int copies of _Field values so flat posting tuples hold only exact
# ``str`` and ``int`` elements (CPython untracks them in a single GC pass,
# whereas IntEnum subclasses stay GC-tracked).
_FIELD_BODY = int(_Field.BODY)
_FIELD_OPENING = int(_Field.OPENING)
_FIELD_TITLE = int(_Field.TITLE)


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

    Postings and prefix/suffix buckets are stored as flat GC-untracked tuples
    of exact ``str`` and ``int`` values rather than per-word ``dict``/``set``
    containers so idle or warm search state does not stall cyclic GC.
    """

    def __init__(self) -> None:
        self.docs: dict[str, _Document] = {}
        #: word -> flat alternating ``(sid0, field_int0, sid1, field_int1, ...)``
        #: tuple (exact ``str``/``int`` only -> untracked by CPython GC).
        self.postings: dict[str, tuple[Any, ...]] = {}
        self.starts: dict[str, tuple[str, ...]] = {}
        self.ends: dict[str, tuple[str, ...]] = {}

    def clear(self) -> None:
        """Drop all retained documents, postings, and prefix/suffix buckets."""
        self.docs.clear()
        self.postings.clear()
        self.starts.clear()
        self.ends.clear()

    def _unpack_posting(self, word: str, dirty: dict[str, dict[str, int]]) -> dict[str, int]:
        mapping = dirty.get(word)
        if mapping is None:
            existing = self.postings.get(word)
            if existing:
                it = iter(existing)
                mapping = dict(zip(it, it))
            else:
                mapping = {}
            dirty[word] = mapping
        return mapping

    def _unpack_bucket(
        self,
        buckets: dict[str, tuple[str, ...]],
        dirty: dict[str, set[str]],
        key: str,
    ) -> set[str]:
        bucket = dirty.get(key)
        if bucket is None:
            bucket = set(buckets.get(key, ()))
            dirty[key] = bucket
        return bucket

    def _drop_dirty(
        self,
        sid: str,
        dirty_postings: dict[str, dict[str, int]],
        dirty_starts: dict[str, set[str]],
        dirty_ends: dict[str, set[str]],
    ) -> None:
        for word in self.docs.pop(sid).words:
            posting = self._unpack_posting(word, dirty_postings)
            posting.pop(sid, None)
            if not posting:
                self._unpack_bucket(self.starts, dirty_starts, word[:2]).discard(word)
                self._unpack_bucket(self.ends, dirty_ends, word[-2:]).discard(word)

    def sync(self, rows: Sequence[SessionRow], digests: dict[str, str]) -> None:
        live_ids = {row.id for row in rows}
        removed = [sid for sid in self.docs if sid not in live_ids]
        dirty_postings: dict[str, dict[str, int]] = {}
        dirty_starts: dict[str, set[str]] = {}
        dirty_ends: dict[str, set[str]] = {}

        for sid in removed:
            self._drop_dirty(sid, dirty_postings, dirty_starts, dirty_ends)

        for row in rows:
            sid = row.id
            name = fork_haystack(row)
            digest = digests.get(sid, "")
            old = self.docs.get(sid)
            if old is not None:
                if old.name == name and old.digest == digest:
                    continue
                self._drop_dirty(sid, dirty_postings, dirty_starts, dirty_ends)
            title = _fold(name)
            body = _fold(digest)
            fields: dict[str, int] = dict.fromkeys(_WORD.findall(body), _FIELD_BODY)
            # Only boost complete words. Slicing an opening mid-token must not
            # create a new term that never occurred in the transcript.
            for match in _WORD.finditer(body):
                if match.start() >= TITLE_HEADROOM:
                    break
                fields[match[0]] = _FIELD_OPENING
            fields.update(dict.fromkeys(_WORD.findall(title), _FIELD_TITLE))
            self.docs[sid] = _Document(name, digest, title, body, tuple(fields))
            for word, field in fields.items():
                posting = self._unpack_posting(word, dirty_postings)
                if not posting:
                    self._unpack_bucket(self.starts, dirty_starts, word[:2]).add(word)
                    self._unpack_bucket(self.ends, dirty_ends, word[-2:]).add(word)
                posting[sid] = field

        for word, mapping in dirty_postings.items():
            if not mapping:
                self.postings.pop(word, None)
            else:
                flat: list[str | int] = []
                for sid, field in mapping.items():
                    flat.append(sid)
                    flat.append(field)
                self.postings[word] = tuple(flat)
        for key, bucket in dirty_starts.items():
            if bucket:
                self.starts[key] = tuple(bucket)
            else:
                self.starts.pop(key, None)
        for key, bucket in dirty_ends.items():
            if bucket:
                self.ends[key] = tuple(bucket)
            else:
                self.ends.pop(key, None)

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
            posting = self.postings.get(word)
            if not posting:
                return
            for i in range(0, len(posting), 2):
                sid: str = posting[i]
                field: int = posting[i + 1]
                if title_only and field != _FIELD_TITLE:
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
            field == _FIELD_TITLE and kind >= _Quality.PREFIX for field, kind in found.values()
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
#: Drop the process-wide relevance postings after 5 minutes of no search so
#: long-lived server processes do not retain search memory indefinitely.
#: Only arm a background timer once the index holds at least
#: ``_IDLE_TIMER_MIN_DOCS`` sessions (small/test corpora skip spawning a timer
#: thread and still expire lazily on the next access or ``clear_if_idle``).
_IDLE_TTL_S = 300.0
_IDLE_TIMER_MIN_DOCS = 64
_LAST_USED = 0.0
_IDLE_TIMER: threading.Timer | None = None


def _schedule_idle_trim_locked(delay: float | None = None) -> None:
    global _IDLE_TIMER
    if _IDLE_TIMER is not None:
        return
    wait = _IDLE_TTL_S if delay is None else max(0.05, delay)
    timer = threading.Timer(wait, _trim_if_idle)
    timer.daemon = True
    timer.name = "lop-search-relevance-trim"
    _IDLE_TIMER = timer
    timer.start()


def _trim_if_idle() -> None:
    global _IDLE_TIMER
    with _LOCK:
        _IDLE_TIMER = None
        if not _INDEX.docs:
            return
        remaining = _IDLE_TTL_S - (time.monotonic() - _LAST_USED)
        if remaining > 0.05:
            _schedule_idle_trim_locked(remaining)
            return
        _INDEX.clear()


def clear_if_idle(*, now: float | None = None) -> bool:
    """Clear ``_INDEX`` if untouched for at least ``_IDLE_TTL_S`` seconds."""
    with _LOCK:
        if not _INDEX.docs:
            return False
        current = time.monotonic() if now is None else now
        if current - _LAST_USED < _IDLE_TTL_S:
            return False
        _INDEX.clear()
        return True


def ranked_matches(
    rows: Sequence[SessionRow],
    query: str,
    digests: dict[str, str],
    deep: dict[str, float],
    extra: set[str],
) -> list[SessionMatch]:
    """Rank without any filesystem work, preserving input order on an exact tie."""
    global _LAST_USED
    needle = _fold(query.strip())
    terms = query_terms(query)
    phrase = " ".join(terms)
    with _LOCK:
        now = time.monotonic()
        if _INDEX.docs and (now - _LAST_USED) >= _IDLE_TTL_S:
            _INDEX.clear()
        _LAST_USED = now
        _INDEX.sync(rows, digests)
        if len(_INDEX.docs) >= _IDLE_TIMER_MIN_DOCS:
            _schedule_idle_trim_locked()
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
