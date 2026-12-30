"""The fetch service: eligibility, the refresh pass, and the read-side merge.

WHERE THIS SITS. ``cache.py`` owns state; ``adapters/`` owns one forge each;
``credentials.py`` owns logins. This module is the only place they meet, and it
is deliberately NOT on the live hook path (the hook writes a dirty MARK; the
network only runs from here).

THE THREE READ PATHS, and what each is allowed to do:

* **The route's GET** never blocks on the network (design §D.6): it merges the
  stored entries into the rows and, when :func:`plan` says something is
  eligible, KICKS a background refresh (single-flight per session) whose
  completion rewrites the index's ``updated_at`` — which is the feed frame's
  revision, so the client refetches and sees the result. That is the whole
  "completion is announced" story: nothing polls, the frame is the poke.
* **The route's POST /refresh** runs the same pass as a background task and
  answers 202 (``force`` bypasses TTLs but never cooling, per design §D.5).
* **The model tool's ``show``** is the one path allowed to AWAIT a fetch: it is
  a model call answering a model's question, not a UI poll. ``list`` reads
  stored state only (``view_rows``), so a bare listing never waits.

ELIGIBILITY (:func:`plan`) composes the design's three throttles: dirty marks
and TTL expiry decide NEED, cooling refuses the HOST, per-key backoff refuses
the KEY. Missing entries are always eligible (first sight of a ref), and a
link-only row (no adapter, unconfirmed host) is never eligible — "never
fetched" is its whole contract.

FAILURE POSTURE (design §D.4). A failed refresh never erases what was known:
the entry keeps its pieces and gets ``refresh_error`` plus ``stale`` so a
reader can tell "this is old" from "this is broken". A 401 survives one fresh
credential re-resolve before the row degrades to ``link_only`` with
"credential rejected"; a rate limit cools the host; a 5xx backs off the key.

REMOTE TEXT IS DATA. Comment bodies reach this module from the network and are
stored and excerpted as quoted data. Nothing here interpolates them into a
prompt, and the classification layer's rule (remote text never reaches option
descriptions) is untouched because this module never feeds it.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Sequence

from local_operator.code_requests import cache as fetch_cache
from local_operator.code_requests import ledger, rounds
from local_operator.code_requests.adapters import (
    FULL_FORGES,
    adapter_for,
    forge_adapter,
    state_of,
)
from local_operator.code_requests.adapters.base import (
    FetchOutcome,
    ForgeHTTPError,
    merge_comments,
)
from local_operator.code_requests.credentials import (
    CredentialError,
    Token,
    borrowed_expired_message,
    resolve,
)
from local_operator.code_requests.refs import Ref

logger = logging.getLogger(__name__)

#: How many refs one session refresh pass will fetch before it stops and lets
#: the next pass continue. A session's row list is normally a handful; the cap
#: bounds a pathological one (a script that opened fifty PRs) without failing.
MAX_REFS_PER_PASS = 24

#: The piece names whose content the round parser reads (GitHub's
#: ``comments``/``reviews``, GitLab's ``notes``). A pass that fetched ANY of
#: these has full bodies in hand and (re)parses; a pass that fetched none of
#: them replays the stored ``convention`` parse instead of re-reading bodies
#: the size bound has truncated (cross-round finding X1).
_COMMENT_PIECES = frozenset({"comments", "reviews", "notes"})

#: Bump when the review grammar changes. Version the full-body parse, NOT the
#: cache row: an offline reader must keep the last good result until refresh.
_PARSE_VERSION = 2

#: The state words whose lane's "awaiting review" default applies (the parser's
#: ``is_open`` argument): a merged/closed request is not awaiting anything.
_OPEN_STATES = frozenset({"open", "draft"})

#: How far a row's FORGE read has got — the wire contract's ``fetch_state``
#: (design §1/§2), computed by :func:`fetch_state` and set by every merge entry
#: point (``view_row`` for the route, ``view_for_ref``/``show`` for the tool).
#: ``pending`` is the wire FACT a UI words as "loading": no read has RESOLVED
#: yet — never ``unauthenticated``, which is a resolved outcome.
FETCH_PENDING = "pending"
FETCH_READY = "ready"
FETCH_STALE = "stale"
FETCH_UNAUTH = "unauthenticated"
FETCH_COOLING = "cooling"
FETCH_FAILED = "failed"
FETCH_UNTRACKED = "untracked"

#: LEGACY fallback only: entries written before ``failure_kind`` existed are
#: classified by whether their message carries one of these markers. Most
#: credential messages name a sign-in, but two do not: the gh/glab spawn
#: failure (``credentials.py`` ``_cli_token``: "could not be asked") — which IS
#: reachable as a stored ``refresh_error`` for a GHES/GitLab host — and the
#: unreachable detect-and-link refusal ("no credential path exists"). Every
#: message the resolver can raise contains one of the three; no NON-credential
#: failure message (``_handle_fetch_error``'s four shapes) contains any
#: (agent review round 1, F1: the original single "sign in" marker missed the
#: spawn failure, so a pre-upgrade entry and a post-upgrade write of the same
#: failure disagreed). New writes never rely on this, and it disappears as
#: entries revalidate.
_CREDENTIAL_HINTS = ("sign in", "could not be asked", "no credential path exists")


@dataclass
class Plan:
    """What a refresh pass should attempt, and what it is deliberately not doing."""

    refs: list[Ref] = field(default_factory=list)
    #: Host -> until, for hosts that are cooling (the pass skips them entirely).
    cooling: dict[str, float] = field(default_factory=dict)
    #: key -> until, for keys in per-key backoff.
    backing_off: dict[str, float] = field(default_factory=dict)
    #: Why each eligible ref is eligible (``missing``/``dirty``/``expired``/``force``),
    #: for tests and for a log line that can explain a refresh wave.
    reasons: dict[str, str] = field(default_factory=dict)


def plan(
    config_dir: Any,
    session_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    force: bool = False,
    keys: Sequence[str] | None = None,
    now: float | None = None,
) -> Plan:
    """Decide which of ``rows`` a refresh pass may fetch, and why.

    Pure with respect to the network; reads the cache's disk tier and the
    session's dirty marks. ``keys`` filters to named refs (the POST body's
    ``keys``); ``force`` bypasses TTLs and dirty marks but NOT cooling or
    backoff — a force must never defeat the host's own rate limit.
    """
    moment = time.time() if now is None else now
    out = Plan()
    selected = {str(item) for item in keys} if keys else None
    dirty = fetch_cache.read_dirty(config_dir, session_id)
    dirty_keys = {str(item) for item in dirty.get("keys") or []}
    dirty_all = bool(dirty.get("all"))
    with fetch_cache.batch_dir_mtimes():
        for raw in rows:
            ref_raw = raw.get("ref")
            ref = Ref.from_payload(ref_raw if isinstance(ref_raw, Mapping) else None)
            if ref is None or not ref.full or ref.forge not in FULL_FORGES:
                continue
            if selected is not None and ref.key not in selected:
                continue
            cooling_until = fetch_cache.cooling_until(ref.host, now=moment)
            if cooling_until is not None:
                out.cooling[ref.host] = cooling_until
                continue
            backoff_until = fetch_cache.key_backoff_until(ref.key, now=moment)
            if backoff_until is not None:
                out.backing_off[ref.key] = backoff_until
                continue
            entry = fetch_cache.read_entry(config_dir, ref)
            is_dirty = dirty_all or ref.key in dirty_keys
            if force:
                reason = "force"
            elif entry is None:
                reason = "missing"
            elif is_dirty:
                reason = "dirty"
            elif fetch_cache.is_expired(entry, forge=ref.forge, now=moment):
                reason = "expired"
            else:
                continue
            out.refs.append(ref)
            out.reasons[ref.key] = reason
            if len(out.refs) >= MAX_REFS_PER_PASS:
                break
    return out


def _error_names_remedy(entry: Mapping[str, Any] | None) -> bool:
    """Whether the stored ``refresh_error`` already carries its own remedy.

    True for a mesh-LENT github.com login that failed (QA round 1, Q1): its
    sentence names the lender and the fix there, and deliberately does NOT
    offer "sign in here" (that would only shadow the arrangement). The generic
    per-forge :func:`link_only_hint` appended after it would contradict it, so
    the row carries the error's remedy alone. Read from the ``lent_by``
    provenance recorded at the failure site, never by matching the copy.
    """
    return bool(entry and entry.get("refresh_error") and entry.get("lent_by"))


def link_only_hint(ref: Mapping[str, Any] | None) -> str:
    """One line of remedy copy for a link-only row, per FORGE (finding X3).

    A UI cannot infer this: a detect-and-link-only forge has no CLI in scope,
    and naming the wrong CLI teaches the wrong fix. ``gh``, ``glab``, and
    ``tea`` are the three logins this slice can consume, so each is named
    against its own family.
    """
    data = ref if isinstance(ref, Mapping) else {}
    forge = str(data.get("forge") or "")
    host = str(data.get("host") or "")
    if forge == "github":
        remedy = (
            "sign in with the gh CLI"
            if host == "github.com"
            else f"sign in with the gh CLI (`gh auth login --hostname {host}`)"
        )
        return f"Link only — {remedy} to track this one."
    if forge == "gitlab":
        remedy = (
            "sign in with the glab CLI"
            if host == "gitlab.com"
            else f"sign in with the glab CLI (`glab auth login --hostname {host}`)"
        )
        return f"Link only — {remedy} to track this one."
    if forge == "gitea":
        remedy = (
            "sign in with the tea CLI"
            if host in ("gitea.com", "codeberg.org")
            else f"sign in with the tea CLI (`tea login add --url https://{host}`)"
        )
        return f"Link only — {remedy} to track this one."
    return "Link only — this host isn't tracked yet."


def fetch_state(
    ref: Ref | Mapping[str, Any] | None,
    entry: Mapping[str, Any] | None,
    *,
    cooling_until: float | None = None,
) -> str:
    """One row's FORGE-read state — the single place ``fetch_state`` is computed.

    Pure read-time facts only (the ref, the stored entry, the in-process cooling
    window): no network, no writes. Both merge entry points call it — ``view_row``
    for the route, ``view_for_ref``/``show`` for the tool — so the surfaces cannot
    drift about whether a row is still loading or has resolved without a login,
    which is the operator defect this field exists to fix.

    ``entry is None`` means NOT YET RESOLVED, never "failed": a resolved failure
    always leaves an entry (``_record_failure`` writes one even for a
    never-fetched ref), while a rate limit writes none and only cools the host.
    A non-fetchable ref (a detect-and-link forge, an unconfirmed host, the
    ambiguous shorthand — anything ``plan`` skips forever) is ``untracked``: its
    link-only sentence is the genuine remedy and must never become pending.

    Per-key backoff is deliberately NOT an input: it is only ever raised on paths
    that also wrote a failure entry, so a backoff alone must not flip a resolved
    failure back to ``pending``. Cooling is applied only where the table says so
    (no entry, or an entry with no pieces and no recorded failure), never over a
    failure whose copy names an action.
    """
    if isinstance(ref, Ref):
        full = bool(ref.full)
        forge = str(ref.forge or "")
    elif isinstance(ref, Mapping):
        full = bool(ref.get("full"))
        forge = str(ref.get("forge") or "")
    else:
        full, forge = False, ""
    if not (full and forge in FULL_FORGES):
        return FETCH_UNTRACKED
    if entry is not None and entry.get("pieces"):
        return FETCH_STALE if (entry.get("stale") or entry.get("refresh_error")) else FETCH_READY
    if entry is None:
        return FETCH_COOLING if cooling_until is not None else FETCH_PENDING
    error = str(entry.get("refresh_error") or "")
    if error:
        # ``failure_kind`` is recorded at the failure site; the message heuristic
        # is only for entries written before that field existed.
        kind = str(entry.get("failure_kind") or "")
        if kind == "credential" or (
            not kind and any(hint in error.lower() for hint in _CREDENTIAL_HINTS)
        ):
            return FETCH_UNAUTH
        return FETCH_FAILED
    return FETCH_COOLING if cooling_until is not None else FETCH_PENDING


def _cooling_stamp(until: float) -> str:
    """A cooling window's end as UTC ISO-8601, for row-level copy and tests."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(until))


def cooling_copy(until: float) -> str:
    """The ONE cooling sentence every surface renders (route row, tool view, tool text).

    The tool and the route must say the same thing about a rate-limited host
    (QA round 3, Q15): a reader comparing the pane with the model's answer
    should not see two different stories about the same wait.
    """
    return f"this host is rate-limited until {_cooling_stamp(until)}; nothing was fetched yet"


#: Maximum character length of ``summary.body_excerpt`` projected onto listing
#: wire rows. Bounded so the per-session listing stays small and predictable for
#: inline PR/MR hover preview cards instead of shipping unbounded markdown bodies.
BODY_EXCERPT_MAX_CHARS = 320

# Every regex below is strictly linear-time O(N) on adversarial untrusted PR/MR
# bodies: tag matching forbids nested ``<`` inside the tag body so failed opens
# cannot rescan overlapping suffixes, and block-level patterns are line-anchored.
_PAREN_OR_NL_RE = re.compile(r"[()\n]")
_HTML_TAG_RE = re.compile(r"<(?:/?[A-Za-z]|![A-Za-z])[^<>]*>")
_BLOCKQUOTE_RE = re.compile(r"(?m)^[ \t]*(?:>[ \t]*)+")
_HEADING_RE = re.compile(r"(?m)^[ \t]*#{1,6}(?:[ \t]+|$)")
_LIST_MARKER_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*+][ \t]+\[[ xX]\](?:[ \t]+|$)|[-*+][ \t]+|\d+\.[ \t]+)"
)
_INLINE_DELIM_RE = re.compile(r"`|\*\*|__|~~")
_TRAILING_PUNCT = " \t\r\n,.;:!?-\u2013\u2014/\\|([{"


def _strip_html_comments(text: str) -> str:
    """Strip ``<!-- ... -->`` HTML comments in linear time.

    Uses ``str.find`` instead of a regex so repeated unclosed ``<!--`` openers
    cannot trigger quadratic backtracking. An unclosed ``<!--`` discards the
    remainder of the text so half-written templates do not leak raw markup.
    """
    if "<!--" not in text:
        return text
    out: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        start = text.find("<!--", pos)
        if start == -1:
            out.append(text[pos:])
            break
        if start > pos:
            out.append(text[pos:start])
        end = text.find("-->", start + 4)
        if end == -1:
            # Unclosed comment: discard through EOF so raw template markup never leaks.
            break
        out.append(" ")
        pos = end + 3
    return "".join(out)


def _parse_fence_open(line: str) -> tuple[str, int] | None:
    """Return ``(fence_char, fence_len)`` if ``line`` opens a CommonMark fence."""
    stripped = line.lstrip(" \t")
    if len(stripped) < 3:
        return None
    char = stripped[0]
    if char not in ("`", "~"):
        return None
    info = stripped.lstrip(char)
    fence_len = len(stripped) - len(info)
    if fence_len < 3:
        return None
    # CommonMark §4.5: backtick fence info strings cannot contain backticks,
    # which also keeps inline ```` ```foo``` ```` spans at line start intact.
    if char == "`" and "`" in info:
        return None
    return char, fence_len


def _is_fence_close(line: str, fence_char: str, min_len: int) -> bool:
    """Return True if ``line`` closes an open fence of ``(fence_char, min_len)``."""
    stripped = line.lstrip(" \t")
    if not stripped or stripped[0] != fence_char:
        return False
    rest = stripped.lstrip(fence_char)
    return (len(stripped) - len(rest)) >= min_len and not rest.strip(" \t")


def _strip_fenced_code_blocks(text: str) -> str:
    """Strip CommonMark fenced code blocks line-by-line in linear time.

    Tracks the active fence character (`` ` `` or ``~``) and length so literal
    triple backticks inside a code block cannot close the fence early and
    swallow prose between two blocks, inline ```` ```code``` ```` spans survive,
    and unclosed fences discard cleanly through EOF.
    """
    if "```" not in text and "~~~" not in text:
        return text
    kept: list[str] = []
    open_char: str | None = None
    open_len = 0
    for line in text.splitlines():
        if open_char is None:
            opened = _parse_fence_open(line)
            if opened is not None:
                open_char, open_len = opened
                continue
            kept.append(line)
        elif _is_fence_close(line, open_char, open_len):
            open_char = None
            open_len = 0
    return "\n".join(kept)


def _build_paren_map(text: str) -> dict[int, int]:
    """Map each ``(`` index to its matching ``)`` on the same line in O(N)."""
    stack: list[int] = []
    matches: dict[int, int] = {}
    for match in _PAREN_OR_NL_RE.finditer(text):
        ch = match.group(0)
        if ch == "(":
            stack.append(match.start())
        elif ch == ")":
            if stack:
                matches[stack.pop()] = match.start()
        else:
            # Markdown link destinations do not span line breaks; clearing per
            # line prevents an unclosed ``(`` on an earlier line from affecting
            # later links.
            stack.clear()
    return matches


def _replace_markdown_links(text: str, *, images_only: bool) -> str:
    """Strip markdown images or unwrap markdown links in strictly linear O(N) time.

    - ``images_only=True`` replaces ``![alt](url)`` with ``" "``.
    - ``images_only=False`` replaces ``[label](url)`` with ``label``.

    Each ``](`` candidate searches backward only up to ``search_floor``, which
    advances past every visited ``](`` so backward scans cover pairwise disjoint
    slices of ``text`` (total work bounded by O(N)). Balanced parentheses inside
    URLs (e.g. ``https://en.wikipedia.org/wiki/Foo_(bar)``) are matched via the
    precomputed single-pass parenthesis map.
    """
    if "](" not in text or ")" not in text:
        return text
    if images_only and "![" not in text:
        return text

    paren_map = _build_paren_map(text)
    if not paren_map:
        return text

    out: list[str] = []
    pos = 0
    search_floor = 0
    next_mid = text.find("](", 0)
    while next_mid != -1:
        close_paren = paren_map.get(next_mid + 1)
        if close_paren is None:
            search_floor = next_mid + 1
            next_mid = text.find("](", next_mid + 2)
            continue

        last_close = text.rfind("]", search_floor, next_mid)
        bracket_floor = max(search_floor, last_close + 1)
        open_bracket = text.rfind("[", bracket_floor, next_mid)
        if open_bracket == -1:
            search_floor = next_mid + 1
            next_mid = text.find("](", next_mid + 2)
            continue

        if images_only:
            if open_bracket <= pos or text[open_bracket - 1] != "!":
                search_floor = next_mid + 1
                next_mid = text.find("](", next_mid + 2)
                continue
            start = open_bracket - 1
            replacement = " "
        else:
            start = open_bracket
            replacement = text[open_bracket + 1 : next_mid]

        if start > pos:
            out.append(text[pos:start])
        out.append(replacement)
        pos = close_paren + 1
        search_floor = pos
        next_mid = text.find("](", pos)

    if pos == 0:
        return text
    if pos < len(text):
        out.append(text[pos:])
    return "".join(out)


def _is_thematic_break(line: str) -> bool:
    """Return True if ``line`` is a standalone markdown thematic break (``---``/``***``/``___``)."""
    stripped = line.strip(" \t")
    if len(stripped) < 3:
        return False
    char = stripped[0]
    if char not in ("-", "*", "_"):
        return False
    # Strip horizontal spaces/tabs and check that >= 3 copies of ``char`` make
    # up the entire line; runs in C time with zero regex backtracking.
    compact = stripped.replace(" ", "").replace("\t", "")
    return len(compact) >= 3 and not compact.lstrip(char)


def _strip_thematic_breaks(text: str) -> str:
    """Remove standalone markdown horizontal-rule lines in linear time."""
    if "-" not in text and "*" not in text and "_" not in text:
        return text
    return "\n".join(line for line in text.splitlines() if not _is_thematic_break(line))


def _body_excerpt(raw: Any, max_chars: int = BODY_EXCERPT_MAX_CHARS) -> str | None:
    """Return a bounded plain-text excerpt of a PR/MR markdown body, or ``None``.

    Projected onto ``CodeRequestRow.summary["body_excerpt"]`` so hover preview
    cards can show a concise description without shipping unbounded raw markdown
    (templates, code fences, embedded screenshots) over the session listing wire.
    """
    if not isinstance(raw, str) or max_chars <= 0:
        return None
    if not raw.strip():
        return None

    text = _strip_html_comments(raw)
    text = _strip_fenced_code_blocks(text)
    # Strip images before links so ``![alt](url)`` does not leave a stray ``!``
    # and linked badges ``[![alt](img)](href)`` collapse cleanly to empty text.
    text = _replace_markdown_links(text, images_only=True)
    if "<" in text and ">" in text:
        text = _HTML_TAG_RE.sub(" ", text)
    text = _replace_markdown_links(text, images_only=False)
    # Strip blockquotes before thematic breaks, headings, and lists so quoted
    # rules/headings/task items (``> ---``, ``> ### Title``, ``> - [x] item``)
    # clean in one pass; strip thematic breaks before list markers so ``* * *``
    # does not leave stray asterisks behind.
    if ">" in text:
        text = _BLOCKQUOTE_RE.sub("", text)
    text = _strip_thematic_breaks(text)
    if "#" in text:
        text = _HEADING_RE.sub("", text)
    text = _LIST_MARKER_RE.sub("", text)
    if "`" in text or "**" in text or "__" in text or "~~" in text:
        text = _INLINE_DELIM_RE.sub("", text)

    cleaned = " ".join(text.split())
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "\u2026"

    limit = max_chars - 1
    cut = cleaned.rfind(" ", 0, limit + 1)
    # Fall back to a hard cut when there is no reasonable word boundary (e.g. a
    # single giant token or a tiny prefix before one) so we do not discard most
    # of the excerpt budget.
    if cut <= 0 or cut < limit // 2:
        prefix = cleaned[:limit]
    else:
        prefix = cleaned[:cut]

    trimmed = prefix.rstrip(_TRAILING_PUNCT)
    if not trimmed:
        trimmed = cleaned[:limit].rstrip()
    return f"{trimmed}\u2026"


def view_row(
    raw: Mapping[str, Any],
    entry: Mapping[str, Any] | None,
    *,
    cooling: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """One index row merged with its stored fetch entry, as the wire draws it.

    The index row's fields pass through; the entry contributes ``summary``,
    ``lanes``, ``fetched_at``, ``stale`` and ``refresh_error``. ``link_only``
    is TRUE unless there is real fetched data to draw: an entry with pieces.
    The reason string follows the server model's precedence — the ref's own
    sentence first (an unconfirmed host, a detect-and-link forge), then the
    entry's refresh error, then the scanner's classification note.
    """
    ref = raw.get("ref")
    ref_map: Mapping[str, Any] = ref if isinstance(ref, Mapping) else {}
    row: dict[str, Any] = {}
    for key in ("key", "relation", "relations", "acts", "mentions", "first_at", "last_at"):
        if key in raw:
            row[key] = raw[key]
    for key in ("via", "inherited_from", "unknown_reason", "evidence"):
        if raw.get(key) is not None:
            row[key] = raw[key]
    row.setdefault("key", str(raw.get("key") or ""))
    # The wire row draws the ref's FLAT fields (the route model's required
    # shape); the index keeps them nested under ``ref``. Copied here so both
    # the route and the tool read one merged dict rather than each unfolding
    # the ref by hand — the kind of second copy that drifts.
    for key in ("url", "forge", "host", "project", "number"):
        if ref_map.get(key) is not None:
            row[key] = ref_map.get(key)
    skip_reason = str(ref_map.get("reason") or "")
    has_pieces = bool(entry and entry.get("pieces"))
    # The row's FORGE-read state (design §2), computed ONCE from read-time
    # facts so the wire states whether the first fetch is still pending
    # rather than leaving a renderer to infer it from copy. The cooling
    # window is read here and reused below — no network, same source the
    # top-level map uses.
    host = str(ref_map.get("host") or "")
    cool_until = fetch_cache.cooling_until(host) if host else None
    state = fetch_state(ref_map, entry, cooling_until=cool_until)
    row["fetch_state"] = state
    if entry is None or not has_pieces:
        row["link_only"] = True
        row["summary"] = None
        row["lanes"] = None
        # The remedy copy, per forge (finding X3) — a flat row field the UI
        # renders instead of guessing a CLI from the forge id itself. It is
        # SUPPRESSED while the row is pending (design §2): a first read that
        # has not resolved must not carry a remedy its reader could act on,
        # and an old UI then shows the bare link fallback instead.
        if state != FETCH_PENDING and not _error_names_remedy(entry):
            row["link_only_hint"] = link_only_hint(ref_map)
        reason = skip_reason or str((entry or {}).get("refresh_error") or "")
        reason = reason or str(raw.get("unknown_reason") or "")
        # A never-fetched row on a COOLING host is not an ordinary link-only:
        # it has a credential and an adapter, will be fetched the moment the
        # window resets, and a reader must not be told "sign in" for a
        # rate-limit wait (QA round 2, Q13).
        if cool_until is not None:
            row["cooling_until"] = cool_until
            if not reason:
                reason = f"cooling — {cooling_copy(cool_until)}"
        if reason:
            row["reason"] = reason
        if entry and entry.get("refresh_error"):
            row["refresh_error"] = str(entry.get("refresh_error"))
    else:
        row["link_only"] = False
        summary = entry.get("summary")
        if isinstance(summary, Mapping):
            row["summary"] = {
                k: summary.get(k)
                for k in (
                    "state",
                    "draft",
                    "title",
                    "head_sha",
                    "head_ref",
                    "base_ref",
                    "author",
                    "created_at",
                    "updated_at",
                )
            }
            # Project a bounded plain-text excerpt instead of exposing the
            # cached raw markdown ``body``, which can hold kilobytes of PR
            # templates, diffs, and screenshots that would bloat the listing wire.
            row["summary"]["body_excerpt"] = _body_excerpt(summary.get("body"))
            row["summary"]["ci"] = entry.get("ci")
            row["summary"]["url"] = str(ref_map.get("url") or "")
            # The UI's row contract reads ``summary.comments``
            # (DesktopCodeRequestSummary.comments in the desktop contract): the
            # count the host reported, null when a host did not — never a
            # rendered 0 (QA round 1, Q7).
            total = entry.get("comments_total")
            row["summary"]["comments"] = int(total) if isinstance(total, (int, float)) else None
        lanes = entry.get("lanes")
        row["lanes"] = lanes if isinstance(lanes, list) else None
        if entry.get("fetched_at") is not None:
            row["fetched_at"] = entry.get("fetched_at")
        if entry.get("stale"):
            row["stale"] = True
        if entry.get("refresh_error"):
            row["refresh_error"] = str(entry.get("refresh_error"))
    return row


def _pick_lane(entry: Mapping[str, Any], lane: str = "agent") -> Mapping[str, Any] | None:
    lanes = entry.get("lanes")
    if not isinstance(lanes, list):
        return None
    for item in lanes:
        if isinstance(item, Mapping) and item.get("lane") == lane:
            return item
    return None


def lane_freshness_note(entry: Mapping[str, Any] | None, head_sha: str = "") -> str:
    """The merge-note's "where is this up to" fragment, or ``""``.

    Built from the parser's own ``state_copy`` (so the note and the UI cannot
    disagree about a state word) plus the two SHAs the reviewer compares. The
    design's example: ``agent review r2 clean, fresh on 9d29452``.
    """
    if entry is None:
        return ""
    lane = _pick_lane(entry)
    if lane is None:
        return ""
    state_copy = str(lane.get("state_copy") or lane.get("state") or "")
    if not state_copy:
        return ""
    number = lane.get("round")
    label = f"agent review r{number}" if number is not None else "agent review"
    freshness = str(lane.get("freshness") or "")
    if freshness == rounds.FRESHNESS_FRESH and head_sha:
        return f"{label} {state_copy} on {head_sha[:7]}"
    if freshness == rounds.FRESHNESS_STALE and head_sha:
        return f"{label} {state_copy}, head {head_sha[:7]}"
    return f"{label} {state_copy}"


def view_for_ref(config_dir: Any, ref: Ref) -> dict[str, Any] | None:
    """The tool-facing view of one ref from the cache alone, or ``None``.

    Same merge as :func:`view_row`, but for a ref that has no index row: the
    tool's ``show`` may name a code request this session never saw, and that
    row is drawn from the cache without entering any ledger. An entry with no
    pieces (a failed first fetch) renders as the link-only view whose reason
    is the failure copy.
    """
    entry = fetch_cache.read_entry(config_dir, ref)
    if entry is None:
        return None
    has_pieces = bool(entry.get("pieces"))
    # The FORGE-read state, same single computation as ``view_row`` (design §2).
    # The cooling window is read here and reused in the else branch below —
    # the tool's own never-fetched view carries the same cooling signal the
    # route's rows do (QA round 2, Q13; one spelling per QA round 3, Q15).
    cool_until = fetch_cache.cooling_until(ref.host)
    state = fetch_state(ref, entry, cooling_until=cool_until)
    summary = entry.get("summary")
    view: dict[str, Any] = {
        "key": ref.key,
        "url": ref.url,
        "forge": ref.forge,
        "host": ref.host,
        "project": ref.project,
        "number": ref.number,
        "link_only": not has_pieces,
        "link_only_reason": ref.reason,
        # The state word the tool renders from — the model must be able to
        # tell a still-pending read from a resolved no-login outcome.
        "fetch_state": state,
        "summary": None,
        "ci": None,
        "lanes": None,
        "comments": [],
        "comments_total": entry.get("comments_total"),
        "fetched_at": entry.get("fetched_at"),
        "checked_at": entry.get("checked_at"),
        "stale": bool(entry.get("stale")),
        "refresh_error": entry.get("refresh_error"),
    }
    if state != FETCH_PENDING and not _error_names_remedy(entry):
        # Same per-forge remedy copy the route's row carries (finding X3),
        # OMITTED rather than None while pending — the same rule as
        # ``view_row`` (design §2): a read that has not resolved must not
        # offer a sign-in its reader could act on.
        view["link_only_hint"] = link_only_hint({"forge": ref.forge, "host": ref.host})
    if has_pieces:
        view["summary"] = dict(summary) if isinstance(summary, Mapping) else None
        view["ci"] = entry.get("ci")
        view["lanes"] = entry.get("lanes") if isinstance(entry.get("lanes"), list) else None
        view["comments"] = convention_comments(entry)
    else:
        if cool_until is not None:
            view["cooling_until"] = cool_until
            view["link_only_reason"] = ref.reason or f"cooling — {cooling_copy(cool_until)}"
        else:
            view["link_only_reason"] = ref.reason or str(
                entry.get("refresh_error") or "no state has been fetched yet"
            )
    return view


def convention_comments(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The stored comments that ARE convention comments, oldest first.

    Derived from the stored piece arrays, never stored twice: the pieces keep
    the (bounded) bodies a later revalidation needs, and this filter is what
    the tool renders. ``parse_comment`` is a first-line regex — cheap enough
    for a per-``show`` call.
    """
    pieces = entry.get("pieces")
    raw_lists: list[Any] = []
    if isinstance(pieces, Mapping):
        for name in ("comments", "reviews", "notes"):
            value = pieces.get(name)
            if isinstance(value, list):
                raw_lists.extend(value)
    merged = merge_comments([item for item in raw_lists if isinstance(item, Mapping)], [])
    out: list[dict[str, Any]] = []
    for item in merged:
        comment = rounds.Comment.from_payload(item)
        if comment is None:
            continue
        if rounds.parse_comment(comment) is not None:
            out.append(item)
    return out


def row_entry(config_dir: Any, raw: Mapping[str, Any]) -> dict[str, Any] | None:
    """Use the same validated ref and disk lookup for badges and full listings."""
    ref = Ref.from_payload(raw.get("ref"))
    return fetch_cache.read_entry(config_dir, ref) if ref is not None else None


def view_rows(config_dir: Any, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Merge every index row with its stored entry (no network, no writes)."""
    with fetch_cache.batch_dir_mtimes():
        return [view_row(raw, row_entry(config_dir, raw)) for raw in rows]


async def show(
    config_dir: Any,
    ref: Ref,
    *,
    force: bool = False,
    timeout_s: float = 25.0,
    session_id: str = "",
) -> dict[str, Any]:
    """Fetch-on-demand for the tool's ``show``: AWAIT a real fetch when needed.

    This is the one path allowed to block on the network (see the module
    docstring): a model asked a question about a specific ref, and an answer
    from a two-hour-old TTL is worse than a 2 s wait. Cooling and per-key
    backoff still refuse (a rate-limited host must not be hammered by a
    model's curiosity); the caller renders whatever is stored, which is the
    same degraded answer a UI gets. A timeout degrades the same way.

    ``session_id`` makes the session's own DIRTY MARKS honour-able here too
    (review round 1, F6): the acted seam marks the ref it just touched, and a
    ``show`` of that ref must not answer from the pre-act state until the TTL
    lapses. The key's mark is consumed on the attempt, under the same ``since``
    race guard the pass uses.
    """
    entry = await asyncio.to_thread(fetch_cache.read_entry, config_dir, ref)
    needs = force or entry is None or fetch_cache.is_expired(entry, forge=ref.forge)
    dirty_at: float | None = None
    if not needs and session_id:
        dirty = await asyncio.to_thread(fetch_cache.read_dirty, config_dir, session_id)
        at = dirty.get("at")
        dirty_at = at if isinstance(at, (int, float)) else None
        # ONLY the key's own mark is a trigger here. A turn-end ``all`` mark
        # says "the session's rows may have moved", not "this ref moved":
        # honouring it made every ``show`` refetch while the mark sat
        # unconsumed by a client pass (review round 2, N3 — three shows, three
        # fetches). The pass that services the session consumes ``all``.
        marked = ref.key in {str(k) for k in dirty.get("keys") or ()}
        needs = marked
    if needs and adapter_for(ref) is not None:
        cooling = fetch_cache.cooling_until(ref.host)
        backing_off = fetch_cache.key_backoff_until(ref.key)
        if cooling is None and backing_off is None:
            try:
                await asyncio.wait_for(
                    refresh_keys(config_dir, [ref], force=force), timeout=timeout_s
                )
            except asyncio.TimeoutError:
                logger.debug("code-request show timed out for %s", ref.key)
            if session_id:
                await asyncio.to_thread(
                    fetch_cache.clear_dirty, config_dir, session_id, keys=[ref.key], since=dirty_at
                )
    view = await asyncio.to_thread(view_for_ref, config_dir, ref)
    if view is not None:
        return view
    # The NEVER-fetched fallback (no entry at all) must carry the same two
    # fields the entry-bearing view does (QA round 3, Q15): the model must
    # see the cooling wait and the per-forge remedy exactly as the UI does,
    # or a rate-limited host reads as "no state has been fetched yet" and a
    # detect-and-link host as a bare link.
    cool_until = fetch_cache.cooling_until(ref.host)
    # The FORGE-read state of a row with no entry: cooling when the host is
    # cooling, untracked for a non-fetchable ref, else pending — the read is
    # still owed (design §6).
    state = fetch_state(ref, None, cooling_until=cool_until)
    fallback: dict[str, Any] = {
        "key": ref.key,
        "url": ref.url,
        "forge": ref.forge,
        "host": ref.host,
        "project": ref.project,
        "number": ref.number,
        "link_only": True,
        "link_only_reason": ref.reason or "no state has been fetched yet",
        "fetch_state": state,
        "summary": None,
        "ci": None,
        "lanes": None,
        "comments": [],
        "fetched_at": None,
        "checked_at": None,
        "stale": False,
        "refresh_error": None,
    }
    if state != FETCH_PENDING:
        # Suppressed while pending — same rule as the other two entry points
        # (design §2): this is the row whose first read is still owed, and a
        # remedy it cannot act on must not reach its reader.
        fallback["link_only_hint"] = link_only_hint({"forge": ref.forge, "host": ref.host})
    if cool_until is not None:
        fallback["cooling_until"] = cool_until
        if not ref.reason:
            fallback["link_only_reason"] = f"cooling — {cooling_copy(cool_until)}"
    return fallback


@dataclass
class RefreshReport:
    """What one refresh pass did, honestly: attempted, changed, refused, failed."""

    attempted: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    cooling: dict[str, float] = field(default_factory=dict)
    backing_off: dict[str, float] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


#: In-flight refresh PASSES, keyed by ``(config_dir, session_id)``. Single-flight
#: per session: a GET that arrives while a pass runs joins it rather than
#: queueing another. Strong references are held here on purpose — a bare
#: ``create_task`` has only a weak referent and can be collected mid-flight
#: (the route's own scan latch documents the same trap).
_SESSION_TASKS: dict[tuple[str, str], "asyncio.Task[RefreshReport]"] = {}

#: The follow-on scope for chained kicks (review round 3, N6): ident -> the
#: UNION of the joined kicks' keys, or None when any joined kick was
#: unfiltered. ``_CHAIN_REGISTERED`` keeps ONE done-callback per in-flight
#: pass so three kicked events do not queue three identical follow-ons.
_CHAIN_SCOPE: dict[tuple[str, str], list[str] | None] = {}
_CHAIN_REGISTERED: set[tuple[str, str]] = set()

#: Per-KEY single-flight locks (design §D.2: "single-flight per key per
#: process"), pruned opportunistically so the map cannot grow without bound.
_KEY_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}


def _key_lock(config_dir: Any, key: str) -> asyncio.Lock:
    ident = (str(config_dir), key)
    lock = _KEY_LOCKS.get(ident)
    if lock is None:
        if len(_KEY_LOCKS) > 512:
            for stale in [item for item, value in _KEY_LOCKS.items() if not value.locked()][:256]:
                _KEY_LOCKS.pop(stale, None)
        lock = asyncio.Lock()
        _KEY_LOCKS[ident] = lock
    return lock


async def probe_shorthand(
    config_dir: Any, ref: Ref, *, timeout_s: float = 15.0
) -> tuple[str, Ref | None]:
    """Resolve an ambiguous ``owner/repo#N`` for ``show``: ``(verdict, ref)``.

    A qualified ref cannot say whether #N is an issue or a pull request, and
    the tool doc + guide advertise the form, so ``show`` makes it work rather
    than advertise dead syntax (QA round 1, Q3). One pull request probe: 200
    promotes the ref to full — the normal show path then fetches and caches it
    — and a 404 reports ``"issue"`` (GitHub numbers issues and pull requests
    from one sequence, so the number exists as an issue, or is invisible to
    this login). Rate limits cool the host; every other outcome is
    ``"unknown"`` and the caller keeps the link-only row it already had. The
    probe never writes the ledger, and the credential gate inside
    :func:`resolve` means an unauthenticated host makes ZERO requests.

    The adapter comes from :func:`adapters.forge_adapter`, NOT
    :func:`adapter_for`: the latter refuses every not-yet-confirmed ref by
    design, and routing the probe through it made this whole path unreachable
    (QA round 2, Q10). The F1 gate still runs FIRST: no credential, no probe.
    """
    adapter = forge_adapter(ref.forge)
    probe = getattr(adapter, "probe_pull", None) if adapter is not None else None
    if probe is None:
        return "unknown", None
    try:
        token = await asyncio.to_thread(resolve, ref.host, ref.forge)
    except CredentialError:
        return "unknown", None
    try:
        verdict = await asyncio.wait_for(probe(ref, token.value), timeout=timeout_s)
    except ForgeHTTPError as exc:
        if exc.kind == "rate_limited":
            fetch_cache.note_rate_limited(
                ref.host, reset_at=exc.reset_at, retry_after=exc.retry_after
            )
        return "unknown", None
    except asyncio.TimeoutError:
        return "unknown", None
    if verdict == "pull":
        # The same identity, now certain: a full ref enters the normal fetch
        # and cache path (and only there does anything get stored).
        return "pull", Ref(ref.forge, ref.host, ref.project, ref.number, ref.url, full=True)
    return (verdict, None) if verdict == "issue" else ("unknown", None)


#: Carries ``refresh_session``'s ``session_id`` across ``refresh_keys`` without
#: widening ``refresh_keys``'s call-site kwargs (callers and test doubles may
#: wrap or monkeypatch ``refresh_keys(config_dir, refs, *, force=False,
#: on_changed=None)`` with the original 4-parameter signature).
_guard_refresh_session_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_guard_refresh_session_id", default=None
)


async def refresh_keys(
    config_dir: Any,
    refs: Sequence[Ref],
    *,
    force: bool = False,
    on_changed: Callable[[str], Awaitable[None]] | None = None,
    session_id: str | None = None,
) -> RefreshReport:
    """Fetch ``refs`` under the key locks, writing entries; never raises for a ref.

    SINGLE-FLIGHT, in the strong sense: a second caller queued on a key's lock
    whose entry was checked by a pass that STARTED after this call began is
    skipped rather than refetched. That is what makes "one pass per key per
    process" true rather than "serialised passes" — the GET that schedules,
    the POST that refreshes and a concurrent ``show`` all collapse into one
    network call when they overlap. A ``force`` pass never skips, and a stale
    entry never skips either (a failed pass must be retried under the key's
    backoff, not treated as fresh).

    ``on_changed`` is awaited once per ref whose content CHANGED (design §3):
    the session pass uses it to touch the index per ref, so a slow pass fills
    the pane progressively instead of holding every row pending until the pass
    ends. Best-effort by design — a callback must never fail a pass — and a
    ref that did not change (a 304, a skipped/throttled ref) never calls it.
    """
    started = time.time()
    effective_session_id = session_id if session_id is not None else _guard_refresh_session_id.get()
    report = RefreshReport()
    for ref in refs:
        async with _key_lock(config_dir, ref.key):
            # RE-CHECK the throttles per ref: the plan's snapshot is taken once,
            # but a 429 on an earlier ref sets HOST cooling mid-pass, and the
            # remaining refs on that host must make zero calls (review round 1,
            # F4a / QA round 1, Q4 — a sibling's success used to clear the
            # cooling within the same pass and the host got hammered anyway).
            # Unconditional, force included: a force must never defeat the
            # host's own rate limit.
            cooling_until = fetch_cache.cooling_until(ref.host)
            if cooling_until is not None:
                report.cooling[ref.host] = cooling_until
                continue
            backoff_until = fetch_cache.key_backoff_until(ref.key)
            if backoff_until is not None:
                report.backing_off[ref.key] = backoff_until
                continue
            if not force:
                current = await asyncio.to_thread(fetch_cache.read_entry, config_dir, ref)
                checked = (current or {}).get("checked_at")
                if (
                    isinstance(checked, (int, float))
                    and checked >= started
                    and not (current or {}).get("stale")
                ):
                    continue
            report.attempted.append(ref.key)
            try:
                changed = await _fetch_one(
                    config_dir, ref, force=force, session_id=effective_session_id
                )
            except Exception:  # noqa: BLE001 - one ref never fails the pass
                logger.warning("code-request refresh failed for %s", ref.key, exc_info=True)
                report.failed[ref.key] = "refresh failed"
                continue
            if changed:
                report.changed.append(ref.key)
                if on_changed is not None:
                    # The fill announcement (design §3): fired while the key lock
                    # is held, so two refs resolving at once (or two passes on
                    # one key) cannot interleave their touches. A callback
                    # exception is logged, never propagated — the pass's job is
                    # fetching, and a missed touch is healed by the end-of-pass
                    # touch ``refresh_session`` still performs.
                    try:
                        await on_changed(ref.key)
                    except Exception:  # noqa: BLE001 - a callback must never fail a pass
                        logger.debug(
                            "code-request change callback failed for %s", ref.key, exc_info=True
                        )
    return report


async def refresh_session(
    config_dir: Any,
    session_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    keys: Sequence[str] | None = None,
    force: bool = False,
) -> RefreshReport:
    """Plan and run one session's refresh pass; touch the index when content moved.

    Consumption rule: the session's dirty marks are cleared on the ATTEMPT (a
    failure lands in the per-key backoff, which is the throttle that must not
    be bypassed). The ``since`` guard keeps a mark that landed DURING the pass.
    """
    moment = time.time()
    dirty = (
        await asyncio.to_thread(fetch_cache.read_dirty, config_dir, session_id)
        if session_id
        else {}
    )
    dirty_at = dirty.get("at")
    planned = await asyncio.to_thread(
        plan, config_dir, session_id, rows, force=force, keys=keys, now=moment
    )
    report = RefreshReport(cooling=dict(planned.cooling), backing_off=dict(planned.backing_off))
    if planned.refs:
        # Per-ref index touches (design §3): the feed probes the index file
        # (``desktop_feed``), so a bump as each ref resolves is what lets the
        # pane fill progressively instead of waiting for the pass to end. The
        # end-of-pass touch below still settles the pass. Best-effort: a
        # missing index is a no-op inside ``touch_index`` itself.
        async def _touch_index(_key: str) -> None:
            try:
                await asyncio.to_thread(ledger.touch_index, config_dir, session_id)
            except Exception:  # noqa: BLE001 - a missing index is not a failure
                logger.debug("could not touch the code-request index", exc_info=True)

        token = _guard_refresh_session_id.set(session_id or None)
        try:
            report = _merge_reports(
                report,
                await refresh_keys(config_dir, planned.refs, force=force, on_changed=_touch_index),
            )
        finally:
            _guard_refresh_session_id.reset(token)
    if session_id:
        attempted_keys = [ref.key for ref in planned.refs]
        # Consume the turn-end/wake ``all`` mark on THIS pass too: the plan above
        # selected every fetchable row (a plan truncated at MAX_REFS_PER_PASS
        # does not pass the flag on), so the mark has been serviced — leaving it
        # would refetch the session on every GET (QA round 1, Q2). Guarded by
        # the same ``since`` snapshot as the keys.
        #
        # A row the plan SKIPPED for cooling or per-key backoff was NOT
        # serviced, and clearing the mark then loses the revalidation those
        # rows were owed (review round 2, N4): a cooling host and an ``all``
        # mark used to clear it while fetching nothing.
        consume_all = (
            bool(dirty.get("all"))
            and len(planned.refs) < MAX_REFS_PER_PASS
            and not planned.cooling
            and not planned.backing_off
            # A keys-scoped pass (an acted kick) serviced ONLY those keys: the
            # "all" mark says every row may have moved, and the filtered-out
            # rows were never looked at (review round 3, N5 — the Q12 kick
            # made this routine). It stays for the pass that covers them.
            and not keys
        )
        await asyncio.to_thread(
            fetch_cache.clear_dirty,
            config_dir,
            session_id,
            keys=attempted_keys,
            since=dirty_at if isinstance(dirty_at, (int, float)) else None,
            consume_all=consume_all,
        )
        if report.changed:
            # The completion signal (design §D.6): the index's own ``updated_at``
            # is what the feed frame and the route both report as ``revision``,
            # so bumping it IS the "fetch finished" announcement. Cache first,
            # index second — the feed watches the index, so its frame never
            # announces data that is not on disk yet.
            try:
                await asyncio.to_thread(ledger.touch_index, config_dir, session_id)
            except Exception:  # noqa: BLE001 - a missing index is not a failure
                logger.debug("could not touch the code-request index", exc_info=True)
    await asyncio.to_thread(fetch_cache.sweep, config_dir)
    return report


def _merge_reports(base: RefreshReport, fresh: RefreshReport) -> RefreshReport:
    base.attempted.extend(fresh.attempted)
    base.changed.extend(fresh.changed)
    base.failed.update(fresh.failed)
    return base


def schedule_session_refresh(
    config_dir: Any,
    session_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    keys: Sequence[str] | None = None,
    force: bool = False,
    chain: bool = False,
) -> bool:
    """Kick a background refresh pass (single-flight); True when one is now running.

    Called from an event loop only (both routes are async). A pass already in
    flight for this session means "joined", not "skip": the caller still
    returns its cached read immediately, which is the GET contract.

    ``chain=True`` is for callers with NO cached read to fall back on — the
    acted seam (review round 3, N6). A JOINED kick is otherwise lost until
    somebody reads: the in-flight pass was planned before the mark landed, so
    the joined caller's keys are never fetched and its feed frame never
    moves. With ``chain``, the joined kicks' scope (the UNION of their keys,
    or unfiltered when any kick had no filter) is scheduled once as a
    follow-on pass when the in-flight one finishes.
    """
    ident = (str(config_dir), session_id)
    existing = _SESSION_TASKS.get(ident)
    if existing is not None and not existing.done():
        if chain:
            if keys:
                # ``None`` is the UNFILTERED sentinel, not "absent": absent
                # means no keys accumulated yet.
                current = _CHAIN_SCOPE.get(ident, [])
                if current is not None:
                    merged = list(current)
                    for key in keys:
                        if key not in merged:
                            merged.append(str(key))
                    _CHAIN_SCOPE[ident] = merged
            else:
                _CHAIN_SCOPE[ident] = None
            if ident not in _CHAIN_REGISTERED:
                _CHAIN_REGISTERED.add(ident)

                def _resume(_finished: Any, ident: tuple[str, str] = ident) -> None:
                    follow = _CHAIN_SCOPE.pop(ident, [])
                    _CHAIN_REGISTERED.discard(ident)
                    schedule_session_refresh(
                        config_dir,
                        session_id,
                        rows,
                        keys=None if follow is None else list(follow),
                        force=force,
                    )

                existing.add_done_callback(_resume)
        return True

    async def _run() -> RefreshReport:
        try:
            return await refresh_session(config_dir, session_id, rows, keys=keys, force=force)
        finally:
            _SESSION_TASKS.pop(ident, None)

    try:
        _SESSION_TASKS[ident] = asyncio.get_running_loop().create_task(
            _run(), name=f"code-requests-refresh:{session_id}"
        )
    except RuntimeError:  # no loop: nothing to schedule on, and that is fine
        return False
    return True


async def _fetch_one(
    config_dir: Any, ref: Ref, *, force: bool = False, session_id: str | None = None
) -> bool:
    """Fetch one ref under the design's failure policy. Returns whether the row changed.

    Never raises for an expected condition: every branch here either writes a
    new entry (returns True) or records why not and returns False. The caller
    (a background pass or the tool's ``show``) treats both as "the pass ran".
    """
    adapter = adapter_for(ref)
    if adapter is None:
        return False
    effective_session_id = session_id if session_id is not None else _guard_refresh_session_id.get()
    prior = await asyncio.to_thread(fetch_cache.read_entry, config_dir, ref)
    try:
        token = await asyncio.to_thread(resolve, ref.host, ref.forge)
    except CredentialError as exc:
        changed = await asyncio.to_thread(
            _record_failure,
            config_dir,
            ref,
            prior,
            exc.message,
            kind="credential",
            lender=exc.lender,
        )
        # A gentle per-key backoff so a poll cannot re-spawn the login probe on
        # every GET; a sign-in is picked up on the next attempt after it.
        fetch_cache.note_key_failure(ref.key)
        return changed
    try:
        outcome = await adapter.fetch(
            ref,
            _validators_of(prior),
            token.value,
            stored=(prior or {}).get("pieces") or {},
        )
    except ForgeHTTPError as exc:
        return await _handle_fetch_error(
            config_dir, ref, prior, exc, token, session_id=effective_session_id
        )
    fetch_cache.clear_key_backoff(ref.key)
    fetch_cache.note_host_success(ref.host)
    entry = _build_entry(ref, prior, outcome, adapter)
    await asyncio.to_thread(fetch_cache.write_entry, config_dir, entry, ref=ref)
    try:
        from local_operator.guard.work_runtime import record_attributed_review_cycle

        record_attributed_review_cycle(
            entry,
            config_dir=config_dir if effective_session_id else None,
            session_id=effective_session_id,
        )
    except Exception:  # noqa: BLE001 -- Guard telemetry never fails forge refreshes
        pass
    return bool(outcome.pieces)


async def _handle_fetch_error(
    config_dir: Any,
    ref: Ref,
    prior: Mapping[str, Any] | None,
    exc: ForgeHTTPError,
    token: Token,
    *,
    session_id: str | None = None,
) -> bool:
    """The failure policy, one branch per ``kind`` (design §D.4)."""
    if exc.kind == "unauthorized":
        # ONE fresh re-resolve, then degrade to link_only. Never an error wall.
        try:
            fresh = await asyncio.to_thread(resolve, ref.host, ref.forge, fresh=True)
        except CredentialError as refusal:
            # A LENT token's failed re-resolve says WHY the lend is gone (owner
            # unreachable, no longer lends, owner login lapsed); that beats the
            # blanket "expired" sentence (review round 1, R1-2). A local arm keeps
            # its rejection copy: its re-resolve failure is the same sign-in fix.
            if token.source == "brokered":
                message, lender = refusal.message, refusal.lender
            else:
                message, lender = _rejected_message(token), ""
            changed = await asyncio.to_thread(
                _record_failure,
                config_dir,
                ref,
                prior,
                message,
                kind="credential",
                lender=lender,
            )
            fetch_cache.note_key_failure(ref.key)
            return changed
        adapter = adapter_for(ref)
        assert adapter is not None
        try:
            outcome = await adapter.fetch(
                ref,
                _validators_of(prior),
                fresh.value,
                stored=(prior or {}).get("pieces") or {},
            )
        except ForgeHTTPError as second:
            if second.kind == "unauthorized":
                changed = await asyncio.to_thread(
                    _record_failure,
                    config_dir,
                    ref,
                    prior,
                    _rejected_message(fresh),
                    kind="credential",
                    lender=fresh.lender if fresh.source == "brokered" else "",
                )
                fetch_cache.note_key_failure(ref.key)
                return changed
            return await _handle_fetch_error(
                config_dir, ref, prior, second, fresh, session_id=session_id
            )
        fetch_cache.clear_key_backoff(ref.key)
        fetch_cache.note_host_success(ref.host)
        entry = _build_entry(ref, prior, outcome, adapter)
        await asyncio.to_thread(fetch_cache.write_entry, config_dir, entry, ref=ref)
        try:
            from local_operator.guard.work_runtime import record_attributed_review_cycle

            record_attributed_review_cycle(
                entry,
                config_dir=config_dir if session_id else None,
                session_id=session_id,
            )
        except Exception:  # noqa: BLE001 -- Guard telemetry never fails forge refreshes
            pass
        return bool(outcome.pieces)
    if exc.kind == "rate_limited":
        fetch_cache.note_rate_limited(ref.host, reset_at=exc.reset_at, retry_after=exc.retry_after)
        # The row keeps its last known data; cooling is a HOST state and is
        # surfaced in the payload, not per row.
        return False
    if exc.kind in ("server", "network"):
        fetch_cache.note_key_failure(ref.key)
        suffix = f" {exc.status}" if exc.status else ""
        return await asyncio.to_thread(
            _record_failure,
            config_dir,
            ref,
            prior,
            f"refresh failed ({exc.kind}{suffix}); keeping the last known data",
            kind=exc.kind,
        )
    if exc.kind == "not_found":
        # A 404 is a row-level condition and a THROTTLED one (review round 1,
        # F3): the row keeps its last known data with the reason, ``checked_at``
        # moves so the TTL paces the retry, and the key backs off — a repeating
        # 404 used to return "changed" every pass, which moved the feed
        # revision and drove a client refetch loop.
        fetch_cache.note_key_failure(ref.key)
        return await asyncio.to_thread(
            _record_failure, config_dir, ref, prior, "not found at the forge", kind="not_found"
        )
    fetch_cache.note_key_failure(ref.key)
    return await asyncio.to_thread(
        _record_failure, config_dir, ref, prior, f"refresh failed (HTTP {exc.status})", kind="http"
    )


_REJECTED = "credential rejected — sign in again with gh/glab, then refresh"
_REJECTED_GITEA = "credential rejected — sign in again with tea, then refresh"


def _rejected_message(token: Token) -> str:
    """The 401 sentence for ``token``: a BORROWED login names its lender.

    "Sign in again with gh" is the wrong remedy on a mesh node — the login the
    forge rejected lives on the device that lent it, and a local sign-in would
    only shadow the arrangement. Every local arm keeps its CLI-matching copy.
    """
    if token.source == "brokered":
        return borrowed_expired_message(token.lender)
    if token.forge == "gitea":
        return _REJECTED_GITEA
    return _REJECTED


def _current_parses(prior: Mapping[str, Any] | None) -> set[str]:
    """Only a full fetch can upgrade a piece; partial refreshes leave others alone."""
    convention = (prior or {}).get("convention")
    if not isinstance(convention, Mapping):
        return set()
    versions, parsed = convention.get("versions"), convention.get("pieces")
    if not isinstance(versions, Mapping) or not isinstance(parsed, Mapping):
        return set()
    return {
        name
        for name in _COMMENT_PIECES
        if versions.get(name) == _PARSE_VERSION and isinstance(parsed.get(name), list)
    }


def _validators_of(prior: Mapping[str, Any] | None) -> dict[str, dict[str, str]]:
    """The stored conditional-request validators, minus any that would force a
    parse of a size-bounded copy.

    A comment piece may answer 304 only while a current fetch-time parse is stored for
    it (``convention.pieces``): ``_build_entry`` replays that parse for a 304'd
    piece. An entry with the piece's comments but no stored parse for it (written
    before the parse was stored) would otherwise answer 304 and be re-parsed from
    the body the size bound truncated, reading a verdict past 4 KiB as
    ``unstated``. Dropping that piece's validators makes the next pass fetch it
    unconditionally, whole, and parse it.
    """
    raw = (prior or {}).get("validators")
    if not isinstance(raw, Mapping):
        return {}
    current = _current_parses(prior)
    return {
        str(piece): {str(k): str(v) for k, v in value.items()}
        for piece, value in raw.items()
        if isinstance(value, Mapping) and (piece not in _COMMENT_PIECES or piece in current)
    }


def _record_failure(
    config_dir: Any,
    ref: Ref,
    prior: Mapping[str, Any] | None,
    message: str,
    *,
    kind: str | None = None,
    lender: str = "",
) -> bool:
    """Keep the last known row, add ``stale`` + ``refresh_error``; True when the
    RENDERED row changed.

    A failure is a cache state like any other (review round 1, F3):
    ``checked_at`` moves so the TTL paces retries instead of every poll
    refetching, and the return value is a CONTENT comparison — a repeated
    identical error must not report "changed", or ``refresh_session`` would
    touch the index and drive the client's refetch loop off a failure that is
    not moving (QA round 1: 5 passes against a 404 moved the revision every
    time). A failure on a never-fetched ref still records the entry: the route
    renders its ``refresh_error`` as the link-only reason, which is exactly the
    "sign in with gh/glab" copy the design asks for.

    ``kind`` is WHY the attempt failed — ``credential``/``network``/``server``/
    ``not_found``/``http`` — recorded at the failure site so ``fetch_state``
    never has to string-match the message (design §2 failure provenance);
    ``_build_entry`` clears it on the next success. Absent on entries written
    before this field existed: readers then fall back to the message heuristic.
    """
    entry = dict(prior or {})
    entry.setdefault("key", ref.key)
    entry.setdefault("forge", ref.forge)
    entry.setdefault("host", ref.host)
    entry.setdefault("project", ref.project)
    entry.setdefault("number", ref.number)
    changed = (
        not prior or not prior.get("stale") or str(prior.get("refresh_error") or "") != message
    )
    entry["refresh_error"] = message
    if kind is not None:
        entry["failure_kind"] = kind
    # ``lent_by`` is the refusal's provenance like ``failure_kind``: the device
    # whose lent login this message is about, so readers know the message
    # already carries its remedy (:func:`_error_names_remedy`). Rewritten on
    # EVERY failure — it explains this message, never an older one.
    if lender:
        entry["lent_by"] = lender
    else:
        entry.pop("lent_by", None)
    entry["stale"] = True
    entry["checked_at"] = round(time.time(), 3)
    fetch_cache.write_entry(config_dir, entry, ref=ref)
    return changed


def _build_entry(
    ref: Ref,
    prior: Mapping[str, Any] | None,
    outcome: FetchOutcome,
    adapter: Any,
) -> dict[str, Any]:
    """The next stored entry: merged pieces, derived state/CI/lanes/comments.

    The bulky comment arrays are DROPPED from the stored pieces after the
    derivation: the top-level ``comments`` (convention bodies only) and
    ``lanes`` are what every reader renders, and keeping a second copy of
    every body would double the entry for the same bytes.

    THE PARSE IS A FETCH-TIME ARTEFACT, kept PER COMMENT PIECE (cross-round
    finding X1, completed by review round 2 N2). It runs on the FULL bodies of
    every piece fetched on this pass, and each piece's result is STORED
    (``convention.pieces``); a rebuild replays the stored passes for pieces
    that did not refetch instead of re-parsing bodies the size bound has
    truncated. Before the fix, a verdict past the 4 KiB cap — #2106's round-2
    review keeps its verdict at char 6708 of 6979 — parsed as ``terminal`` on
    the fetch that saw the full text and as ``unstated`` on the next pass that
    re-read the capped copy, including the MIXED case where one piece
    refetched and the other answered 304.
    """
    moment = round(time.time(), 3)
    pieces, validators = fetch_cache.merge_pieces(prior, outcome)
    state = state_of(adapter, pieces) or str((prior or {}).get("state") or "")
    all_comments = adapter.comments(pieces)
    head_sha = ""
    summary_piece = pieces.get("summary")
    if isinstance(summary_piece, Mapping):
        head_sha = str(summary_piece.get("head_sha") or "")
    # The state word is the SERVICE's to spell (the adapters keep the host's
    # raw fields): the stored summary carries it so every reader of
    # ``summary.state`` sees one answer, and ``states(head_sha=...)`` is what
    # turns a reviewed-SHA into fresh/stale — calling it without the head is
    # how every lane silently reads "freshness unknown".
    summary = dict(summary_piece) if isinstance(summary_piece, Mapping) else {}
    summary["state"] = state
    # THE PARSE IS A FETCH-TIME ARTEFACT, kept PER COMMENT PIECE (review round
    # 2, N2). A piece fetched on THIS pass is parsed from its full bodies; a
    # piece that answered 304 replays the passes stored for it, never the
    # capped copy the size bound left in ``pieces``. Combining the groups
    # reproduces the one-shot parse exactly (created_at order + renumbering),
    # so the mixed case — a new review landing beside an unchanged long issue
    # comment — cannot degrade a clean verdict to ``unstated``.
    stored_convention = (prior or {}).get("convention") if isinstance(prior, Mapping) else None
    stored_pieces = (
        stored_convention.get("pieces")
        if isinstance(stored_convention, Mapping)
        and isinstance(stored_convention.get("pieces"), Mapping)
        else None
    )
    current = _current_parses(prior)
    piece_groups: dict[str, list[Any]] = {}
    piece_ignored: dict[str, list[str]] = {}
    stored_ignored = (
        stored_convention.get("ignored")
        if isinstance(stored_convention, Mapping)
        and isinstance(stored_convention.get("ignored"), Mapping)
        else None
    )
    for name in sorted(_COMMENT_PIECES):
        if name in outcome.pieces:
            current.add(name)
            piece_report = rounds.parse(adapter.comments({name: pieces.get(name)}))
            piece_groups[name] = piece_report.passes
            piece_ignored[name] = list(piece_report.ignored)
            continue
        payload = stored_pieces.get(name) if isinstance(stored_pieces, Mapping) else None
        if isinstance(payload, list):
            piece_groups[name] = [
                item
                for item in (rounds.ReviewPass.from_payload(entry_) for entry_ in payload)
                if item is not None
            ]
            # The ignored ids replay WITH their piece (review round 3, N7):
            # a 304-replayed piece contributes no fresh parse, and dropping
            # the stored list made diagnostics vanish on every quiet pass.
            replayed = stored_ignored.get(name) if isinstance(stored_ignored, Mapping) else None
            piece_ignored[name] = (
                [str(item) for item in replayed] if isinstance(replayed, list) else []
            )
            continue
        # No stored parse for this piece: a pre-upgrade entry, or a piece this
        # host never returned. Best effort from the stored (possibly capped)
        # copy — one pass, then the piece has its own stored parse.
        piece_report = rounds.parse(adapter.comments({name: pieces.get(name)}))
        piece_groups[name] = piece_report.passes
        piece_ignored[name] = list(piece_report.ignored)
    report = rounds.RoundReport.combine(list(piece_groups.values()))
    report.ignored[:] = [item for name in sorted(piece_ignored) for item in piece_ignored[name]]
    states = report.states(head_sha or None, is_open=state in _OPEN_STATES)
    lanes = [item.to_payload() for item in states]
    entry: dict[str, Any] = {
        "key": ref.key,
        "forge": ref.forge,
        "host": ref.host,
        "project": ref.project,
        "number": ref.number,
        # The pieces KEEP their comment arrays: a 304 on a later refresh must
        # still answer `comments()` from what is stored, and ``cache._bound``
        # is what keeps those arrays small (bodies capped, newest kept).
        "pieces": dict(pieces),
        "validators": validators,
        "summary": summary,
        "state": state,
        "ci": adapter.ci(pieces) if state else None,
        "lanes": lanes,
        # The fetch-time parse, per piece, replayed across non-refetching
        # rebuilds; see the docstring and the block above. Small: passes carry
        # verdict text, not bodies.
        "convention": {
            "versions": {name: _PARSE_VERSION for name in sorted(current)},
            "pieces": {
                name: [item.to_payload() for item in group] for name, group in piece_groups.items()
            },
            "ignored": {name: list(items) for name, items in piece_ignored.items()},
        },
        "comments_total": len(all_comments),
        "checked_at": moment,
        "fetched_at": moment if outcome.pieces else (prior or {}).get("fetched_at", moment),
        "refresh_error": None,
        # A success clears the failure provenance with the message it explains
        # (design §2): ``fetch_state`` reads ``failure_kind`` as "the LAST
        # attempt's failure", so a stale kind must not outlive its error.
        "failure_kind": None,
        "lent_by": None,
        "stale": False,
    }
    return entry


__all__ = [
    "FETCH_COOLING",
    "FETCH_FAILED",
    "FETCH_PENDING",
    "FETCH_READY",
    "FETCH_STALE",
    "FETCH_UNAUTH",
    "FETCH_UNTRACKED",
    "MAX_REFS_PER_PASS",
    "Plan",
    "RefreshReport",
    "convention_comments",
    "fetch_state",
    "lane_freshness_note",
    "plan",
    "refresh_keys",
    "refresh_session",
    "schedule_session_refresh",
    "show",
    "view_for_ref",
    "view_row",
    "view_rows",
]
