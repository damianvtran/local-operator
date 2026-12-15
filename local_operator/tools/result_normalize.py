"""Deterministic normalization of tool-result text before it enters context.

Why this exists
---------------
Tool results are what a long or short agent session actually pays for. On a
measured paired run (12 Pergamon enrichment records, 2026-11-23) tool results
were ~95% of all prompt-cache writes, and inside fetched page text the
markdown *link targets* alone were 24.7% of the characters and image markup
another 4.0%. Those bytes carry almost no evidence: navigation bullets,
relative wiki links, ``#cite_note`` anchors, tracking pixels and icon images.
Every token of them is written to the cache once and then re-read on every
later turn, so the cost grows with session length. An offline replay of the
real run through this transform re-priced the candidate arm from 0.939x to
0.864x Claude Code (0.806x in ``strip-links``) with no cited fact lost: every
fact the raw page states outside a URL (44 of 45, and 58 of 58 in the second
arm) is still in the normalized text of the page it was cited from.

What it does (``normalize_markdown``)
-------------------------------------
Only text that looks like web/markdown content is touched: it must carry an
absolute or protocol-relative link, an image or a Wikipedia cite marker
(``_MARKDOWN_SIGNAL``). Anything else -- a source file, a regex, a log, ``ps``
output -- is returned byte for byte, because ``handlers[name](arg)`` is code,
not a link, and its line numbers and spacing are evidence.

* ``![alt](src)`` becomes ``alt``; an image with empty alt is dropped.
* A list item that is exactly one *on-site* link (root-path ``/x``, fragment
  ``#x`` or ``javascript:`` target, anchor of at most
  ``NAV_ANCHOR_MAX_CHARS``) is site navigation and is dropped -- unless such
  items are most of the text's non-blank lines, in which case they are the
  content (a docs index) and stay as text. A one-link item with an absolute
  or file-relative target (a search result, a reading list, a README's
  ``docs/install.md``) is never dropped; it follows the link rules below like
  any other line.
* Wikipedia ``[[24]](#cite_note-24)`` markers are dropped. A bare ``[24]`` is
  never touched: it collides with code (``list[0]``) and footnote syntax.
* Link hover titles (``[a](url "title")``) are dropped.
* A link is only ``[text](target)`` whose ``[`` is not glued to an identifier
  or ``]`` (nor to a ``)`` that did not close a link) and whose target is
  URL-shaped. On-site targets (leading ``/``, ``#``, ``?``) and
  ``javascript:`` pseudo-links become their anchor text.
* File-relative targets (``./a.md``, ``../b.md``, or a scheme-less string
  containing ``/`` such as ``docs/c.md``) name the file holding the content,
  so the path always survives: ``prose-links`` keeps ``[text](path)``,
  ``strip-links`` writes ``text (path)``.
* Absolute ``http(s)`` and protocol-relative ``//`` targets with non-empty
  anchor text survive, in
  ``prose-links`` mode, on *prose* lines (>= 80 visible characters) and on any
  line whose only link is that absolute one (a search result, a README
  reference); in ``strip-links`` mode every such target becomes its anchor
  text. These links are how a navigation-style long task finds its next page
  and what a citation-bound task cites, so the default keeps them (the replay
  measured one link-only discovered fetch in 52).
* Other schemes (``mailto:``, ``tel:``) and non-URL targets are left exactly
  as written: the target may be the datum itself (a contact address).
* A line no rule changed is copied byte for byte (spacing inside a line is
  never collapsed). A changed line loses trailing spaces, and a changed line
  left with nothing but whitespace or a bare list marker is dropped. Only runs
  of 3+ blank lines shrink (to 2), and a trailing newline is kept.
* Fenced code blocks, indented code blocks and inline code spans are copied
  verbatim.

``normalize_tool_text`` routes JSON payloads (the common MCP shape, e.g.
``{"url": ..., "content": ...}``) through a structural walk instead: only
string leaves of >= 200 characters that contain whitespace are normalized;
keys, key order, numbers and short values (ids, URLs, offsets) are untouched.
The value is re-emitted compactly only when a leaf actually changed --
otherwise the server's bytes are kept -- and never when a number would change
value (``1e400``, 20 significant digits, ``NaN``). Lone surrogates (a string
cut mid-emoji) stay ``\\uXXXX`` escapes so the result still encodes as UTF-8.
Citation-bound workflows compare the exact ``url`` string they fetched, so a
URL field must never change.

Constraints
-----------
* **Cache byte-stability.** The transform is applied ONCE, when the
  ``ToolResult`` is created, and the normalized bytes are what is persisted.
  Replay and resume therefore re-send identical bytes and no cached prefix is
  invalidated. It must be pure, deterministic (no clock, locale, hash order or
  environment) and idempotent (``f(f(x)) == f(x)``) so a result that passes
  through twice -- a resumed spill, a re-imported transcript -- cannot drift.
  Idempotence is by construction: the transform repeats until it is a fixed
  point (``MAX_PASSES``), and a text that never settles is sent unchanged.
* **Never worse than off.** Any output that cannot be encoded as UTF-8 falls
  back to the exact input.
* **No evidence removed.** Nothing here selects passages, deduplicates or
  truncates page text: those levers measurably dropped cited support. The
  two narrow exceptions are each replayed against every cited fact (41/41
  kept on run 2): search-hit snippets are clipped (below) and dropped for a
  URL the session already showed (``elide_seen_snippets``) -- discovery text,
  never a source. Page text itself is never cut: a heading-based "drop the
  References / See also / Notes sections" lever was tried and removed (PR
  #4540 review M2/M3, QA Q1) because a ``# Notes`` comment in fetched code, a
  README's ``## Notes`` or a setext heading made it delete author content,
  for a measured -0.0016x. The raw server payload is kept in
  ``details["server_result"]`` (never sent to a model).
* **Errors are not normalized.** An error body is diagnostics, often small,
  and its exact text matters more than its size.

Search-hit snippet clipping (``clip_search_hits``)
--------------------------------------------------
A *search* tool's hit list is the one place this module shortens text, and it
is the only exception to "nothing truncates" above. Why: on the same paired
run every search hit carried a provider snippet of 1,098 characters on
average (median 1,161, max 1,510, 213 hits) and a ``published_date`` that was
null on 213 of 213. Snippets exist to choose what to fetch, not to cite -- the
built-in ``web_search`` tool has clipped them to 320 characters for exactly
that reason -- yet the MCP path passed them whole, and each one is re-read on
every later turn. Replayed through the real module, clipping hit snippets to
400 characters re-priced the candidate arm from 0.864x to 0.707x Claude Code
(``prose-links``; 0.806x to 0.648x in ``strip-links``) with every
search-discovered cited URL still naming its subject in its title, clipped
snippet or url (39/39 and 43/43 across the two arms). 320 lost one of 43, so
the MCP default is 400. Fetched pages are never clipped, so every cited fact
the page supports is still there.

Constraints: it applies only to a tool whose bare MCP name has ``search``
as a whole word (``is_search_tool``), only to a JSON list whose every item is a hit
object (a ``title`` key plus a URL-shaped key, see ``_is_hit``), and inside a
hit only to snippet-like string fields (``SNIPPET_KEYS``) and empty fields.
URL-keyed and ``title`` values are never touched (citation-bound workflows
compare the exact ``url`` they fetched). It runs inside the fixed-point loop,
so it is idempotent: a clipped field is at most ``max_chars`` long and is
never clipped again. ``0`` disables it, and ``off`` normalization disables it
too (``off`` stays the byte-identical escape hatch).

How to disable
--------------
``/settings`` -> ``mcp.result_normalization`` (or ``lop config edit``;
``values.mcp.result_normalization`` in ``config.yml``): ``prose-links``
(default), ``strip-links``, or ``off``. ``off`` is byte-identical to the
behaviour before this module. Read per result, so an edit lands on the next
MCP call. ``mcp.search_snippet_chars`` (default 400; ``0`` = keep snippets
whole) sets the hit-snippet clip on its own. ``mcp.result_text_rendering``
(default on) switches the lossless JSON -> text rendering of hit lists and
fetched pages (``render_result_text``) on its own.

Result shaping v2 (seen-URL elision, text rendering and the glued/cut link
fix) re-priced POC run 2 from 0.658x to 0.627x Claude Code
(``strip-links``, the run's mode) with 41/41 cited facts, 233/233 ``url``
fields byte-equal and 39/39 cited search discoveries still naming their
subject (structural-economy replay, PR description).
"""

from __future__ import annotations

import bisect
import decimal
import json
import math
import re
from collections.abc import Callable
from typing import Any, Final, Literal

NormalizationMode = Literal["prose-links", "strip-links", "off"]

#: The registry default and the value an unreadable/unknown setting falls back to.
RESULT_NORMALIZATION_DEFAULT: Final[NormalizationMode] = "prose-links"
RESULT_NORMALIZATION_MODES: Final[tuple[NormalizationMode, ...]] = (
    "prose-links",
    "strip-links",
    "off",
)
#: ``config.yml`` path of the ``mcp.result_normalization`` setting. Read by
#: ``mcp.manager.read_result_normalization_mode`` (this module does no I/O).
RESULT_NORMALIZATION_PATH: Final = ("mcp", "result_normalization")

#: Default for ``mcp.search_snippet_chars``: the longest a snippet-like field
#: of a search hit may stay (``0`` = never clip). 400, not the built-in
#: ``web_search`` tool's 320: on the replayed run 320 hid the subject name of
#: one of 43 search-discovered cited URLs and 400 hid none (module docstring).
SEARCH_SNIPPET_CHARS_DEFAULT: Final = 400
#: ``config.yml`` path of ``mcp.search_snippet_chars``; read by
#: ``mcp.manager.read_search_snippet_chars``.
SEARCH_SNIPPET_CHARS_PATH: Final = ("mcp", "search_snippet_chars")
#: The registry's upper bound. A cap above any measured snippet (max 1,510
#: chars on the replayed run) is effectively "off"; the bound only stops a
#: typo from becoming a multi-megabyte integer in the config.
SEARCH_SNIPPET_CHARS_MAX: Final = 100_000

#: Fields of a search hit that hold discovery text: provider snippets
#: (Tavily ``snippet``/``content``, Exa ``text``/``summary``, Brave
#: ``description``). Only these are clipped; every other field (ids, dates,
#: scores, ``title``, any URL-shaped key) is copied as is.
SNIPPET_KEYS: Final = frozenset({"snippet", "content", "description", "text", "summary"})
#: The words of a tool name: an uppercase run not followed by lowercase
#: (``HTTP`` in ``HTTPSearch``), a capitalised or lowercase word, or a digit
#: run. Anything else (``_``, ``-``, ``.``, spaces) separates words, so
#: ``searchWeb``, ``tavily-search`` and ``brave_web_search`` each yield a
#: ``search`` word while ``research`` and ``elasticsearch`` stay one word.
_NAME_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def clip_snippet(text: str, limit: int) -> str:
    """Collapse whitespace and cut ``text`` to at most ``limit`` characters.

    The one snippet clipper: the built-in ``web_search`` tool and the MCP
    search-hit clip both use it, so a snippet looks the same whichever path
    found it. A cut text ends with ``…`` and is exactly ``limit`` characters
    or fewer, so clipping it again changes nothing.
    """
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def is_search_tool(tool_name: str) -> bool:
    """Whether an MCP tool's BARE name (as the server lists it) marks a search.

    The bare name, never the harness label ``mcp__<server>_<tool>``: a server
    called ``elasticsearch`` or ``research`` must not turn its fetch or
    document-read tool into a "search" whose content gets clipped.

    ``search`` must be a whole word of the name (split on ``_``, ``-``,
    ``.``, camelCase and digits), not a substring: ``perplexity_research``,
    ``deep_researcher_check`` or ``elasticsearch_get_document`` return
    documents or reports whose body IS the answer, and clipping their text
    fields as if they were discovery snippets would drop cited content
    (agent review R1 / QA Q1 on PR #4525).
    """
    return any(word.lower() == "search" for word in _NAME_WORD.findall(tool_name))


#: A line with at least this many visible characters (links rendered as their
#: anchor text) is prose; its absolute links are kept in ``prose-links`` mode.
#: 80 is the threshold the replay was measured at: nav bars, breadcrumbs,
#: headings and table cells fall below it, running sentences above it.
PROSE_LINE_MIN_CHARS: Final = 80

#: JSON string leaves shorter than this are identifiers, URLs, titles or
#: snippets too small to carry markup worth removing; leaving them alone keeps
#: every short field byte-equal.
JSON_LEAF_MIN_CHARS: Final = 200

#: A one-link list item pointing on-site (relative/fragment target) whose
#: anchor is at most this long is navigation chrome ("Home", "Talk", "Edit
#: links") and is dropped. Longer anchors are content titles and are kept as
#: text. See ``_nav_item`` for the measured distribution behind the number.
NAV_ANCHOR_MAX_CHARS: Final = 40

#: ``normalize_tool_text`` repeats the transform until it stops changing the
#: text (that is what makes ``f(f(x)) == f(x)`` hold); real inputs settle on
#: the second pass. The count INCLUDES the final pass that confirms nothing
#: changed, so at most ``MAX_PASSES - 1`` passes may change the text. A text
#: still changing after that is returned exactly as the server sent it --
#: also a fixed point, so idempotence holds.
MAX_PASSES: Final = 4

# A link destination: no whitespace or parens, except one balanced level of
# parens (Wikipedia's ``Foo_(bar)`` titles). The two alternatives start with
# disjoint characters, so the repetition cannot backtrack catastrophically.
_DEST = r"(?:[^()\s]|\([^()\s]*\))*"
_TITLE = r"""(?:\s+(?:"[^"\n]*"|'[^'\n]*'))?"""
# Anchor text is bounded so a long line full of unmatched ``[`` cannot turn
# the scan quadratic; a real anchor is far shorter than this. It may not
# contain ``[`` either, so ``[[a](b)](c)`` matches only the inner link and
# the outer one is reached on the next pass (see ``normalize_tool_text``).
_ANCHOR = r"([^\[\]\n]{0,1000})"
# A ``[`` glued to an identifier, ``]`` or ``)`` is an index or a call --
# ``handlers[name](arg)``, ``callbacks[0](fn)``, ``f(x)[i](y)`` -- never a
# link. Costs a converter's rare ``word[link](/x)`` with no space; that line
# keeps its markup, which only costs savings.
# A ``[`` right after ``)`` is a call result being indexed (``f(x)[i](y)``)
# UNLESS that ``)`` closed a link the same scan just matched: converters emit
# adjacent ``<a>`` tags with no space (``[a](/x)[b](/y)``). A lookbehind
# cannot tell the two apart, so ``_sub_links`` makes that call.
#
# EXCEPT when the destination is absolute (``http(s)://`` or ``//``): code
# indexing never takes an absolute URL as its argument, while infobox cells
# glue a label to its link (``Preceded by[Carolyn Parrish](https://...)``,
# ``p[Canada](https://...)``) -- 3 of the 8 ``](http`` leaks left in the
# run-2 fetches (structural-economy §6). The lookahead re-reads the anchor
# with the same bound, so it adds no unbounded scan.
_GLUED_ABSOLUTE = r"(?=\[[^\[\]\n]{0,1000}\]\(\s*(?i:https?:)?//)"
_NOT_GLUED = r"(?:(?<![\w\]])|" + _GLUED_ABSOLUTE + ")"
_IMAGE = re.compile(r"!\[" + _ANCHOR + r"\]\(\s*" + _DEST + _TITLE + r"\s*\)")
_LINK = re.compile(_NOT_GLUED + r"\[" + _ANCHOR + r"\]\(\s*(" + _DEST + ")" + _TITLE + r"\s*\)")
_CITE = re.compile(r"\[\[[^\]\s]{1,12}\]\]\(#cite_note[^)\s]*\)")
_LIST_MARKER = re.compile(r"^\s*(?:[*+-]|\d{1,9}[.)])(?:\s+|$)")
_ONE_LINK_ITEM = re.compile(r"^\s*(?:[*+-]|\d{1,9}[.)])\s+" + _LINK.pattern + r"\s*$")
_MARKER_ONLY = re.compile(r"^\s*(?:[*+-]|\d{1,9}[.)])\s*$")
# A link or image whose target was cut by a server's chunk boundary: an
# absolute target with no closing ``)`` running to the end of the text (an
# unclosed ``(`` inside it is the ``Foo_(bar`` Wikipedia title being cut).
# 5 of the 8 ``](http`` leaks on run 2 were these (structural-economy §6);
# one of them was cut inside the scheme itself (``[Pierre Poilievre](http``),
# so a scheme cut at ``http`` or later (``https``, ``http:``, ``https:/``)
# counts too -- but never a shorter one: ``handlers[key](h`` or
# ``cfg[name](ht`` at a chunk cut is code (PR #4540 review m2, QA Q2), and
# ``http`` is the shortest prefix that is a URL rather than an identifier.
# Any other short target (``handlers[name](arg``) keeps its bytes. Only text
# that already passed ``_MARKDOWN_SIGNAL`` reaches it (``normalize_markdown``).
_TRUNCATED_LINK = re.compile(
    r"!?\[([^\[\]\n]{0,1000})\]\(\s*"
    r"(?:(?i:https?:)?//(?:[^()\s]|\([^()\s]*\))*(?:\([^()\s]*)?"
    r"|(?i:https?(?::/?)?))\Z"
)
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_BACKTICKS = re.compile(r"`+")
# Absolute: ``http(s)://`` or protocol-relative ``//host/...`` (another host
# as surely as an ``https://`` link, so it is treated like one).
_ABSOLUTE = re.compile(r"^(?:https?:)?//", re.IGNORECASE)
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
# On-site: resolves against the fetched page's own origin -- a root path, a
# fragment, a query or a ``javascript:`` pseudo-link. These are the targets
# of site chrome (menus, TOCs, edit links) and carry no evidence on their own.
_ON_SITE = re.compile(r"^(?:/(?!/)|#|\?|javascript:)", re.IGNORECASE)
# Nav-droppable: exactly the on-site classes the replay corpus's 395 dropped
# one-link items used (199 root ``/...``, 189 ``#...``, 7 ``javascript:``;
# QA round 2, PR #4514). ``?`` never occurred, so it is not dropped.
_NAV_TARGET = re.compile(r"^(?:/(?!/)|#|javascript:)", re.IGNORECASE)
_URLISH_KEY = re.compile(r"(?:^|_)(?:url|uri|href|link)s?$", re.IGNORECASE)
# What makes a text web/markdown content rather than code, a log or a table:
# an absolute or protocol-relative link, an image, or a Wikipedia cite marker.
# Fetched pages always carry at least one; a source file, a regex or ``ps``
# output essentially never does, and without one the text is sent untouched.
_MARKDOWN_SIGNAL = re.compile(
    r"\]\(\s*(?:https?:)?//|!\[[^\[\]\n]{0,1000}\]\(|\[\[[^\]\s]{1,12}\]\]\(#cite_note",
    re.IGNORECASE,
)


def _indent_width(line: str) -> int:
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4 - width % 4
        else:
            break
    return width


def _is_blank(line: str) -> bool:
    return not line.strip()


def _split_code(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Partition lines into ``(is_code, lines)`` runs.

    Fences follow CommonMark: a closing fence uses the same character and is at
    least as long; an unclosed fence runs to the end. An indented code block
    starts at a line indented >= 4 columns after a blank line (or the start),
    whose own text is not a list marker and whose preceding non-blank line is
    not a list item -- otherwise it is a list continuation, which markdown
    renders as text. Being conservative only costs savings, never content.
    """
    runs: list[tuple[bool, list[str]]] = []

    def emit(is_code: bool, line: str) -> None:
        if runs and runs[-1][0] == is_code:
            runs[-1][1].append(line)
        else:
            runs.append((is_code, [line]))

    i = 0
    last_text: str | None = None  # last non-blank, non-code line
    while i < len(lines):
        line = lines[i]
        fence = _FENCE_OPEN.match(line)
        if fence:
            marker = fence.group(1)
            closing = re.compile(
                r"^ {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*$"
            )
            emit(True, line)
            i += 1
            while i < len(lines):
                emit(True, lines[i])
                i += 1
                if closing.match(lines[i - 1]):
                    break
            last_text = None
            continue
        prev_blank = i == 0 or _is_blank(lines[i - 1])
        if (
            prev_blank
            and _indent_width(line) >= 4
            and not _is_blank(line)
            and not _LIST_MARKER.match(line)
            and not (
                last_text is not None
                and (_LIST_MARKER.match(last_text) or _indent_width(last_text) >= 2)
            )
        ):
            # Consume the block: indented lines and interior blank lines.
            j = i
            while j < len(lines) and (_indent_width(lines[j]) >= 4 or _is_blank(lines[j])):
                j += 1
            while j > i and _is_blank(lines[j - 1]):
                j -= 1  # trailing blanks belong to the text that follows
            for k in range(i, j):
                emit(True, lines[k])
            i = j
            last_text = None
            continue
        emit(False, line)
        if not _is_blank(line):
            last_text = line
        i += 1
    return runs


def _inline_code_spans(line: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each inline code span, CommonMark-style.

    An opening backtick run closes at the next run of exactly the same length;
    a run with no closer is literal text. Pairing precomputed runs keeps this
    linear -- a backreference regex rescans to the end of the line for every
    unmatched backtick, which is quadratic on minified script text.
    """
    runs = [(m.start(), m.end()) for m in _BACKTICKS.finditer(line)]
    by_length: dict[int, list[int]] = {}
    for index, (start, end) in enumerate(runs):
        by_length.setdefault(end - start, []).append(index)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(runs):
        start, end = runs[i]
        same = by_length[end - start]
        position = bisect.bisect_right(same, i)
        if position == len(same):
            i += 1  # no closer: a literal backtick run
            continue
        closer = same[position]
        spans.append((start, runs[closer][1]))
        i = closer + 1
    return spans


def _outside_inline_code(line: str, transform: Any) -> str:
    """Apply ``transform`` to the parts of ``line`` outside inline code spans."""
    if "`" not in line:
        return transform(line)
    out: list[str] = []
    pos = 0
    for start, end in _inline_code_spans(line):
        out.append(transform(line[pos:start]))
        out.append(line[start:end])
        pos = end
    out.append(transform(line[pos:]))
    return "".join(out)


def _is_file_relative(target: str) -> bool:
    """A path relative to the DOCUMENT: ``./a.md``, ``../b.md``, ``docs/c.md``.

    Unlike an on-site target, the path itself is evidence: in a README or a
    docs index it is the only record of which file holds the content (QA Q4,
    PR #4514: ``- [Install guide](docs/install.md)`` must not vanish). Only
    URL-shaped strings qualify -- a leading ``./``/``../`` or a scheme-less
    string containing ``/``. A bare word or expression (``arg``, ``*args``,
    ``\\d+``, ``foo|bar``) is not a target, so code that merely looks like
    ``[x](y)`` is never rewritten.
    """
    if target.startswith(("./", "../")):
        return True
    return (
        "/" in target
        and not _SCHEME.match(target)
        and not _ON_SITE.match(target)
        and not _ABSOLUTE.match(target)
    )


def _is_link_target(target: str) -> bool:
    """URL-shaped: what makes ``[x](y)`` a link rather than code."""
    return bool(
        _ABSOLUTE.match(target)
        or _ON_SITE.match(target)
        or _SCHEME.match(target)
        or _is_file_relative(target)
    )


def _sub_links(seg: str, repl: Callable[[re.Match[str]], str]) -> str:
    """``_LINK.sub(repl, seg)``, plus adjacent links (``[a](/x)[b](/y)``).

    A match right after ``)`` is taken only when that ``)`` ended a link this
    scan already accepted; otherwise it is code (``f(x)[i](y)``) and is left
    exactly as written. See ``_NOT_GLUED``.
    """
    last_end = -1

    def guarded(match: re.Match[str]) -> str:
        nonlocal last_end
        start = match.start()
        if (
            start
            and seg[start - 1] == ")"
            and start != last_end
            # ``(1957)[Hong Kong](https://...)``: an absolute target is a
            # link even after a ``)``, for the reason given at ``_NOT_GLUED``.
            and not _ABSOLUTE.match(match.group(2))
        ):
            return match.group(0)
        if _is_link_target(match.group(2)):
            last_end = match.end()
        return repl(match)

    return _LINK.sub(guarded, seg)


def _strip_media(line: str) -> str:
    """Images become their alt text and cite markers go (outside inline code)."""
    return _outside_inline_code(
        line, lambda seg: _CITE.sub("", _IMAGE.sub(lambda m: m.group(1).strip(), seg))
    )


def _strip_truncated_tail(line: str) -> str:
    """Cut a final ``[anchor](http...`` with no ``)`` to its anchor.

    Called only on the LAST line of a text block, and only outside code: the
    target was cut by the server's chunk boundary, so it is a broken URL the
    model can neither fetch nor cite, while the anchor is content. A
    completed link, a non-absolute target (``handlers[name](arg``) or a tail
    inside an inline code span keeps its bytes.
    """
    if "](" not in line:
        return line
    match = _TRUNCATED_LINK.search(line)
    if match is None:
        return line
    if any(start <= match.start() < end for start, end in _inline_code_spans(line)):
        return line
    return line[: match.start()] + match.group(1)


def _nav_item(line: str) -> bool:
    """A list item that is exactly one short on-site link: site navigation.

    Absolute targets never qualify -- a list of absolute links is a search
    result list, a reading list or a README's references, i.e. the content.
    The 40-character anchor bound comes from the replay corpus (106 fetched
    pages of the 2026-11-23 paired run, PR #4514): its 606 on-site one-link
    items had anchors of median 14, p90 28, p95 35, p99 50 and max 77
    characters; 40 drops 96.7% of them, and keeping the longer tail as text
    cost 344 of ~137k normalized cl100k tokens.
    """
    match = _ONE_LINK_ITEM.match(line)
    return (
        match is not None
        and _NAV_TARGET.match(match.group(2)) is not None
        and len(match.group(1).strip()) <= NAV_ANCHOR_MAX_CHARS
    )


def _is_table_row(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped.startswith("|"):
        return False
    # The opening pipe is structural. Find a second separator, not cell text
    # like `a|b` or a literal pipe escaped by an odd run of backslashes.
    start = len(line) - len(stripped) + 1
    spans = iter(_inline_code_spans(line))
    span = next(spans, None)
    while (pipe := line.find("|", start)) != -1:
        while span is not None and span[1] <= pipe:
            span = next(spans, None)
        if span is not None and span[0] <= pipe:
            start = span[1]
            continue
        before = pipe
        while before > 0 and line[before - 1] == "\\":
            before -= 1
        if (pipe - before) % 2 == 0:
            return True
        start = pipe + 1
    return False


def _normalize_line(original: str, line: str, keep_prose_links: bool, drop_nav: bool) -> str | None:
    """Normalize one text line (``line`` = ``original`` after ``_strip_media``).

    ``None`` drops the line. A line no rule changed is returned byte-for-byte:
    spacing inside a line is never collapsed (column layouts and code survive).
    """
    if drop_nav and _nav_item(line):
        return None

    table = keep_prose_links and _is_table_row(line)
    targets: list[str] = []

    def as_text(match: re.Match[str]) -> str:
        target = match.group(2)
        if _ABSOLUTE.match(target) or _ON_SITE.match(target) or _is_file_relative(target):
            targets.append(target)
            return match.group(1)
        return match.group(0)

    visible = _outside_inline_code(line, lambda seg: _sub_links(seg, as_text))
    # A short line whose ONLY link is absolute -- a search result, a reading
    # list entry, a README reference -- is often the one place the model learns
    # which URL to fetch or cite, so ``prose-links`` keeps it like prose. A nav
    # bar or breadcrumb carries several links per line (or on-site targets,
    # handled above), so it still loses its targets.
    single_absolute = len(targets) == 1 and _ABSOLUTE.match(targets[0]) is not None
    prose = keep_prose_links and (
        single_absolute or len(" ".join(visible.split())) >= PROSE_LINE_MIN_CHARS
    )

    def relink(match: re.Match[str]) -> str:
        anchor, target = match.group(1), match.group(2)
        if _ABSOLUTE.match(target):
            if prose and anchor.strip():
                return f"[{anchor}]({target})"
            return anchor
        if _ON_SITE.match(target):
            # A link in a directory cell can be the only identifier for its row.
            if table and target.startswith("/") and anchor.strip():
                return f"[{anchor}]({target})"
            return anchor
        if _is_file_relative(target):
            # The path names the file holding the content, so it survives in
            # both modes; ``strip-links`` only drops the markup around it.
            if keep_prose_links:
                return f"[{anchor}]({target})"
            text = anchor.strip()
            return f"{anchor} ({target})" if text and text != target else target
        # mailto:, tel: and other schemes (the target may be the datum), and
        # anything not URL-shaped (code), stay exactly as written.
        return match.group(0)

    line = _outside_inline_code(line, lambda seg: _sub_links(seg, relink))
    if line == original:
        return line
    line = line.rstrip(" \t")
    if _is_blank(line) or _MARKER_ONLY.match(line):
        return None  # the line was only scaffolding (an icon, a cite, an empty bullet)
    return line


def normalize_markdown(text: str, *, keep_prose_links: bool = True) -> str:
    """Remove link/image/citation scaffolding from markdown/web ``text``.

    Text without a markdown signal (``_MARKDOWN_SIGNAL``) is returned
    unchanged. Pure and deterministic; ``normalize_tool_text`` adds the
    fixed-point loop that makes it idempotent. See the module docstring.
    """
    # The web-markdown gate (PR #4514) covers the cut-tail fix too: a text
    # with no absolute link, image or cite marker is code, a log or a table,
    # and its last line keeps its bytes even when it ends ``[x](http``.
    if not text or not _MARKDOWN_SIGNAL.search(text):
        return text
    # A trailing newline is a terminator, not a blank line: keep it exactly.
    body, terminator = (text[:-1], "\n") if text.endswith("\n") else (text, "")
    runs = [
        (is_code, run, run if is_code else [_strip_media(line) for line in run])
        for is_code, run in _split_code(body.split("\n"))
    ]
    if runs and not runs[-1][0]:
        # The text's final line (not code) may end in a link the server's
        # chunk boundary cut; see ``_strip_truncated_tail``.
        last_staged = runs[-1][2]
        last_staged[-1] = _strip_truncated_tail(last_staged[-1])
    # On-site nav bullets are chrome around content; when they ARE most of the
    # result (a docs index, a sitemap tool) they are the content and stay.
    nonblank = sum(1 for _, run, _ in runs for line in run if not _is_blank(line))
    nav = sum(1 for is_code, _, staged in runs if not is_code for line in staged if _nav_item(line))
    drop_nav = nav * 2 <= nonblank

    out: list[str] = []
    dropped = False  # a line was removed since the last one kept
    for is_code, run, staged in runs:
        if is_code:
            out.extend(run)
            dropped = False
            continue
        for original, line in zip(run, staged):
            normalized = _normalize_line(original, line, keep_prose_links, drop_nav)
            if normalized is None:
                dropped = True
                continue
            if _is_blank(normalized) and not out and dropped:
                # Removed leading chrome must not leave the text opening on a
                # blank line; a blank line the server sent first still stays.
                continue
            if _is_blank(normalized) and out and _is_blank(out[-1]):
                # Removing lines must not open a gap; elsewhere only runs of 3+
                # blank lines shrink (to 2), so line layout stays recognisable.
                if dropped or (len(out) > 1 and _is_blank(out[-2])):
                    continue
            out.append(normalized)
            dropped = False
    return "\n".join(out) + terminator


class _DuplicateKey(Exception):
    pass


class _LossyNumber(Exception):
    """A JSON number that would not re-emit with the same value."""


def _pairs_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            # Re-emitting would silently drop one of the values; leave the
            # payload exactly as the server sent it instead.
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _exact_float(token: str) -> float:
    # ``1e400`` would re-emit as ``Infinity`` (invalid JSON) and
    # ``0.1234567890123456789`` would lose digits a Decimal-backed server
    # meant. Spelling may change (``1.50`` -> ``1.5``); the value may not.
    value = float(token)
    if not math.isfinite(value) or decimal.Decimal(repr(value)) != decimal.Decimal(token):
        raise _LossyNumber(token)
    return value


def _reject_constant(token: str) -> float:
    raise _LossyNumber(token)  # NaN / Infinity are not JSON; never re-emit them


def _escape_surrogate(match: re.Match[str]) -> str:
    return "\\u%04x" % ord(match.group())


# A Python ``str`` from ``json.loads`` joins valid surrogate pairs, so any
# surrogate left is lone (a server that cut a string mid-emoji). Written raw
# it cannot be UTF-8 encoded and every later provider request fails; as a
# ``\uXXXX`` escape it is valid JSON with the same parsed value.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _walk(value: Any, keep_prose_links: bool, changed: list[bool], key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {k: _walk(v, keep_prose_links, changed, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, keep_prose_links, changed, key) for v in value]
    if (
        isinstance(value, str)
        and len(value) >= JSON_LEAF_MIN_CHARS
        and any(c.isspace() for c in value)
        and not (key is not None and _URLISH_KEY.search(key))
    ):
        normalized = normalize_markdown(value, keep_prose_links=keep_prose_links)
        if normalized != value:
            changed.append(True)
        return normalized
    return value


def _is_hit(item: Any) -> bool:
    if not isinstance(item, dict) or "title" not in item:
        return False
    return any(isinstance(k, str) and _URLISH_KEY.search(k) for k in item)


def _is_hit_list(value: list[Any]) -> bool:
    # EVERY item must be a hit and at least one must carry discovery text: a
    # mixed list, or a bare list of {title, url} links, is something other
    # than a provider's ranked results and stays as the server sent it.
    return (
        bool(value)
        and all(_is_hit(item) for item in value)
        and any(isinstance(item.get(k), str) for item in value for k in SNIPPET_KEYS)
    )


def _protected(key: str) -> bool:
    return key == "title" or bool(_URLISH_KEY.search(key))


def _clip_hit(item: dict[str, Any], max_chars: int, changed: list[bool]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in item.items():
        if _protected(key):
            out[key] = value
            continue
        if value is None or value == "" or value == [] or value == {}:
            # Empty fields carry nothing yet cost tokens on every later turn
            # (``published_date: null`` on 213/213 replayed hits).
            changed.append(True)
            continue
        if key in SNIPPET_KEYS and isinstance(value, str) and len(value) > max_chars:
            # Only an OVER-long field is rewritten, so a short snippet keeps
            # its exact bytes (``clip_snippet`` would also fold its spacing).
            value = clip_snippet(value, max_chars)
            changed.append(True)
        out[key] = value
    return out


def clip_search_hits(value: Any, max_chars: int, changed: list[bool]) -> Any:
    """Clip snippet fields and drop empty fields of every hit list in ``value``.

    A hit list may sit anywhere in the payload: top level, a ``results``
    array (Tavily, Exa) or deeper (Brave's ``web.results``). The caller gates
    on the tool being a search (``is_search_tool``); see the module docstring
    for the measurement and the constraints. Appends to ``changed`` when it
    rewrites anything, the contract ``_walk`` uses.
    """
    if isinstance(value, dict):
        return {k: clip_search_hits(v, max_chars, changed) for k, v in value.items()}
    if isinstance(value, list):
        if _is_hit_list(value):
            return [_clip_hit(item, max_chars, changed) for item in value]
        return [clip_search_hits(v, max_chars, changed) for v in value]
    return value


# --- seen-URL snippet elision --------------------------------------------


def seen_url_key(url: str) -> str:
    """The key under which a URL counts as "already shown" in a session.

    Deliberately trivial -- the fragment and trailing slashes go, nothing
    else -- because two URLs that differ in scheme, host case, ``www.`` or a
    query are not provably the same page, and a false match would hide a
    snippet the model never saw. Used only to compare; the emitted ``url``
    field is never rewritten.
    """
    return url.split("#", 1)[0].rstrip("/")


def _hit_url(item: dict[str, Any]) -> str | None:
    """A hit's URL: its ``url`` field, else its first URL-shaped string field."""
    url = item.get("url")
    if isinstance(url, str):
        return url
    for key, value in item.items():
        if isinstance(key, str) and _URLISH_KEY.search(key) and isinstance(value, str):
            return value
    return None


def elide_seen_snippets(value: Any, seen: frozenset[str], changed: list[bool]) -> Any:
    """Drop the snippet fields of every hit whose URL the session already showed.

    Why: on POC run 2, 32 of 184 search hits repeated a URL the model had
    already been shown (24 by a sibling search in the same turn, the rest by
    an earlier search or a fetch), and each repeat re-sent its snippet into
    the cache, to be re-read on every later turn. The repeat keeps its title
    and URL -- so ranking, discovery and the citation key are unchanged --
    and loses only the discovery text the model already has (a snippet is a
    lead, never a source). Replay: -0.015x Claude Code.

    ``seen`` holds ``seen_url_key`` keys; the caller (the MCP bridge's
    per-session ``SeenUrlLedger``) passes a snapshot, so this stays pure and
    a second pass over its own output with the same snapshot changes
    nothing. Only hit lists (``_is_hit_list``) are touched, under the same
    search-tool gate as ``clip_search_hits``.
    """
    if not seen:
        return value
    if isinstance(value, dict):
        return {k: elide_seen_snippets(v, seen, changed) for k, v in value.items()}
    if isinstance(value, list):
        if not _is_hit_list(value):
            return [elide_seen_snippets(v, seen, changed) for v in value]
        out: list[Any] = []
        for item in value:
            url = _hit_url(item)
            if url is not None and seen_url_key(url) in seen and SNIPPET_KEYS & item.keys():
                item = {k: v for k, v in item.items() if k not in SNIPPET_KEYS}
                changed.append(True)
            out.append(item)
        return out
    return value


def _strict_json(text: str) -> Any:
    """``text`` parsed the way ``_normalize_once`` parses it, or ``None``."""
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs_without_duplicates,
            parse_float=_exact_float,
            parse_constant=_reject_constant,
        )
    except (_DuplicateKey, _LossyNumber, ValueError, RecursionError):
        return None


def _is_page_payload(value: Any) -> bool:
    """A single fetched web page: ``{"url": <absolute http(s)>, "content": str, ...}``."""
    return (
        isinstance(value, dict)
        and isinstance(value.get("content"), str)
        and isinstance(value.get("url"), str)
        and _ABSOLUTE.match(value["url"]) is not None
    )


def shown_urls(text: str, *, tool_name: str = "") -> list[str]:
    """The URLs a result shows the model, in order: hit URLs and a page's URL.

    Read from the server's text (before normalization). Hit lists count only
    from a search tool (``is_search_tool``), matching where elision applies;
    a fetched page's ``url`` counts from any tool. The bridge records only the
    ones that survive into the text the model actually receives (a spill can
    cut a tail off).
    """
    parsed = _strict_json(text)
    if parsed is None:
        return []
    urls: list[str] = []
    if _is_page_payload(parsed):
        urls.append(parsed["url"])
    if is_search_tool(tool_name):

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                if _is_hit_list(value):
                    urls.extend(u for item in value if (u := _hit_url(item)) is not None)
                else:
                    for child in value:
                        visit(child)

        visit(parsed)
    return urls


# --- JSON -> text rendering -------------------------------------------------
#
# Why: a JSON result spends tokens on keys, quotes and escapes -- the run-2
# fetched pages alone carried 3,827 escaped ``\n`` -- and every one is
# written to the cache and re-read each later turn. Rendering the two
# dominant shapes as text saved 6.0% (fetch) / 3.2% (search) of their tokens
# on the replay (-0.017x Claude Code) with every field kept.
#
# Grammar (the inverse is mechanical; ``tests/unit/test_tool_result_normalize.py``
# carries a reference decoder that round-trips every case):
#
# * SCALAR ``enc(v)``: a string is written raw when it is non-empty, has no
#   leading/trailing whitespace, no ``\n``/``\r``, no lone surrogate, and does
#   NOT parse as JSON (so ``"0"``, ``"true"``, ``"null"``, ``"[1]"`` are not
#   raw). Everything else -- other strings, numbers, booleans, null, nested
#   lists and objects -- is compact single-line JSON. Decode: ``json.loads``
#   it; if that fails it is the raw string.
# * SLOT ``slot(v)``: ``enc(v)``, but a raw string that looks like a field
#   line (``key: ...``) is JSON-encoded instead, so slots and fields cannot
#   be confused.
# * Search hit list (search tools only; ``_is_rendered_hit_list``: every item
#   a hit, with or without a snippet left, and every hit carrying ``title``
#   and ``url``):
#       <key>: enc(value)        each top-level field, in order
#       <hit-key>:               the ONE top-level hit list, at its position
#       N. enc(title)            hit N (1-based)
#          slot(url)             3-space indent, always present
#          slot(snippet)         only when the hit has a ``snippet`` key
#          <key>: enc(value)     every other hit field, in order
#   A top-level hit list (no wrapping object) is just the ``N.`` blocks.
#   Decode: a column-0 ``key: v`` is a field, a bare ``key:`` opens the hit
#   list; ``N. `` opens a hit; its first indented line is the url, a second
#   one that is not ``key: v`` is the snippet, the rest are fields.
# * Fetched page (``{"url": <absolute http(s)>, "content": str, ...}``, any
#   tool; ``_is_page_payload``):
#       <key>: enc(value)        every field except ``content``, in order
#       (blank line)
#       <content, raw>           to the end of the text
#   Decode: split at the first blank line (header values are single-line and
#   never empty).
#
# Losslessness is JSON-value equality: object key ORDER may differ (a hit's
# ``title``/``url``/``snippet`` come first, a page's ``content`` last), which
# RFC 8259 objects do not carry as data. Keys must look like identifiers
# (``_FIELD_KEY``); any other shape -- nested hit lists (Brave's
# ``web.results``), two hit lists, non-search lists such as GitHub issues,
# arbitrary JSON -- stays JSON unless it satisfies the reversible record-table grammar below.
#
# Constraints: ``url`` values appear byte-equal (a URL is always raw unless
# it would be ambiguous). A rendering that the markdown pass would itself
# rewrite (a short title still holding image markup) is not used, so
# ``normalize_tool_text`` stays idempotent by construction. Gated by
# ``mcp.result_text_rendering`` (A/B switch) and never under ``off``.

#: ``config.yml`` path and registry default of ``mcp.result_text_rendering``;
#: read by ``mcp.manager.read_result_text_rendering``.
RESULT_TEXT_RENDERING_PATH: Final = ("mcp", "result_text_rendering")
RESULT_TEXT_RENDERING_DEFAULT: Final = True

_FIELD_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*\Z")
_FIELD_LINE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*:(?: |\Z)")
_HIT_INDENT: Final = "   "


def _is_plain(value: str) -> bool:
    if not value or value != value.strip() or "\n" in value or "\r" in value:
        return False
    if _LONE_SURROGATE.search(value):
        return False
    try:
        json.loads(value)
    except ValueError:
        return True
    except RecursionError:
        return False
    return False


def _json_scalar(value: Any) -> str:
    out = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return _LONE_SURROGATE.sub(_escape_surrogate, out)


def _enc(value: Any) -> str:
    if isinstance(value, str) and _is_plain(value):
        return value
    return _json_scalar(value)


def _slot(value: Any) -> str:
    out = _enc(value)
    return _json_scalar(value) if _FIELD_LINE.match(out) else out


def _render_hits(hits: list[dict[str, Any]]) -> list[str] | None:
    lines: list[str] = []
    for number, hit in enumerate(hits, 1):
        if "title" not in hit or "url" not in hit:
            return None
        extras = [k for k in hit if k not in ("title", "url", "snippet")]
        if not all(_FIELD_KEY.match(k) for k in extras):
            return None
        lines.append(f"{number}. {_enc(hit['title'])}")
        lines.append(_HIT_INDENT + _slot(hit["url"]))
        if "snippet" in hit:
            lines.append(_HIT_INDENT + _slot(hit["snippet"]))
        lines.extend(f"{_HIT_INDENT}{key}: {_enc(hit[key])}" for key in extras)
    return lines


def _is_rendered_hit_list(value: Any) -> bool:
    # ``_is_hit_list`` minus its "some hit carries a snippet" clause: once
    # seen-URL elision has dropped every snippet (a repeated search), the list
    # is still the search's ranked hits and renders the same way (found on the
    # real-path run: an all-seen repeat search fell back to JSON).
    return isinstance(value, list) and bool(value) and all(_is_hit(item) for item in value)


def _render_search(parsed: Any) -> str | None:
    if isinstance(parsed, list):
        hits = _render_hits(parsed) if _is_rendered_hit_list(parsed) else None
        return None if hits is None else "\n".join(hits)
    if not isinstance(parsed, dict) or not all(_FIELD_KEY.match(k) for k in parsed):
        return None
    hit_keys = [k for k, v in parsed.items() if _is_rendered_hit_list(v)]
    if len(hit_keys) != 1:
        return None
    lines: list[str] = []
    for key, value in parsed.items():
        if key == hit_keys[0]:
            hits = _render_hits(value)
            if hits is None:
                return None
            lines.append(f"{key}:")
            lines.extend(hits)
        else:
            lines.append(f"{key}: {_enc(value)}")
    return "\n".join(lines)


# The first object is the literal row template: every subsequent tuple expands by
# substituting its raw JSON tokens into that template, including its whitespace.
# Outer separators and (in a window) both boundary fragments remain literal.
_TABLE = "JSON records (first object defines columns; following arrays are rows):\n"
# Work in the existing unreadable-spill inline budget (24k chars; observed
# fetch windows max 12k). Large documents keep the established spill path
# instead of allocating a second in-memory token/row representation first.
_TABLE_MAX_CHARS = 24_000
_END_TABLE = "\nEnd JSON records.\n"
_JSON_WS = re.compile(r"[ \t\r\n]*")
_ROW_DECODER = json.JSONDecoder(
    object_pairs_hook=_pairs_without_duplicates,
    parse_float=str,
    parse_int=str,
    parse_constant=_reject_constant,
)


def _skip_ws(text: str, pos: int) -> int:
    # JSON whitespace is ASCII only; the empty match always succeeds.
    match = _JSON_WS.match(text, pos)
    assert match is not None
    return match.end()


def _record(text: str, pos: int) -> tuple[int, list[str], list[str]]:
    """One complete record: skeleton alternating with unmodified value tokens."""
    start = pos
    pos = _skip_ws(text, pos + 1)
    parts: list[str] = []
    values: list[str] = []
    seen: set[str] = set()
    while text[pos] == '"':
        key, pos = _ROW_DECODER.raw_decode(text, pos)
        if key in seen:
            raise _DuplicateKey(key)
        seen.add(key)
        pos = _skip_ws(text, pos)
        if text[pos] != ":":
            raise ValueError
        pos = _skip_ws(text, pos + 1)
        parts.append(text[start:pos])
        _, end = _ROW_DECODER.raw_decode(text, pos)
        values.append(text[pos:end])
        start = end
        pos = _skip_ws(text, end)
        if text[pos] == "}":
            parts.append(text[start : pos + 1])
            return pos + 1, parts, values
        if text[pos] != ",":
            break
        pos = _skip_ws(text, pos + 1)
    raise ValueError


def _columnar(text: str, *, window: bool = False) -> str:
    """Accept a whole JSON record array/map or a conservatively framed window.

    Never hunt for objects inside prose/code/quotes. A clipped boundary row
    is opaque; only complete interior rows may use the template.
    Each cursor advances monotonically; invalid or differently formatted rows
    invalidate the entire candidate rather than silently changing the grammar.
    """
    original = text
    if len(text) > _TABLE_MAX_CHARS:
        return original
    # Blank lines do not end Markdown indented code; keep the content line verbatim.
    first_line = next((line for line in text.split("\n") if line.strip()), "")
    # CommonMark measures indentation in columns, with a tab stop every four.
    col = 0
    for ch in first_line:
        if ch == " ":
            col += 1
        elif ch == "\t":
            col += 4 - (col % 4)
        else:
            break
    if col >= 4 or _TABLE in text or _END_TABLE in text:
        return original
    prefix, suffix = "", ""
    if window:
        # Never search repeatedly from candidate brace positions. Try exactly
        # one framing; below we prove both cuts are literal fragments of a
        # known row. An ambiguous cut inside a quoted value normally fails.
        first, last = text.find("},"), text.rfind("},")
        if first < 0 or first >= last or "```" in text or "~~~" in text:
            return original
        prefix, text, suffix = text[: first + 2], text[first + 2 : last + 2], text[last + 2 :]
    head = _skip_ws(text, 0)
    if not window and text[head : head + 1] not in ("[", "{"):
        return text
    pos = head if window else head + 1
    keyed = text[head : head + 1] == ('"' if window else "{")
    ids: set[str] = set()
    chunks = [prefix, _TABLE, text[:pos]]
    template = None
    try:
        while True:
            start = pos
            pos = _skip_ws(text, pos)
            chunks.append(text[start:pos])
            record_start = pos
            if keyed:
                if text[pos] != '"':
                    raise ValueError
                key, end = _ROW_DECODER.raw_decode(text, pos)
                if key in ids:
                    raise _DuplicateKey(key)
                ids.add(key)
                end = _skip_ws(text, end)
                if text[end] != ":":
                    raise ValueError
                end = _skip_ws(text, end + 1)
                chunks.append(text[pos:end])
                pos = end
            if text[pos] != "{":
                raise ValueError
            end, parts, values = _record(text, pos)
            if template is None:
                template = parts
                if window:
                    exemplar = text[record_start:end]
                    if not (exemplar + ",").endswith(prefix) or not exemplar.startswith(
                        suffix.lstrip(" \t\r\n")
                    ):
                        return original
                chunks.append(text[pos:end])
            elif parts == template:
                chunks.extend(("[", ",".join(values), "]"))
            else:
                raise ValueError
            pos = _skip_ws(text, end)
            chunks.append(text[end : pos + 1])
            if not window and text[pos] == ("}" if keyed else "]"):
                if text[pos + 1 :].strip(" \t\r\n"):
                    raise ValueError
                chunks.append(text[pos + 1 :])
                break
            if text[pos] != ",":
                raise ValueError
            pos += 1
            if window and pos == len(text):
                break
    except (IndexError, ValueError, _DuplicateKey, _LossyNumber, RecursionError):
        return original
    output = "".join(chunks) + (_END_TABLE + suffix if window else "")
    return output if len(output) < len(original) else original


def _render_page(parsed: Any) -> str | None:
    # ``_is_page_payload``: the ``url`` must be an absolute web URL. A
    # repository file tool's ``{"url": "src/app.py", "content": ...}`` is
    # not a fetched page and keeps its JSON (PR #4540 review m3).
    if not (_is_page_payload(parsed) and all(_FIELD_KEY.match(k) for k in parsed)):
        return None
    content = parsed["content"]
    if _LONE_SURROGATE.search(content):
        return None  # raw, it could not be sent as UTF-8; JSON keeps the escape
    header = [f"{k}: {_enc(v)}" for k, v in parsed.items() if k != "content"]
    # Only a declared JSON resource with a genuine offset may expose interior
    # rows; an arbitrary markdown fetch can contain identical code examples.
    window = (
        parsed["url"].split("?", 1)[0].endswith(".json")
        and type(parsed.get("offset")) is int
        and parsed["offset"] > 0
        and type(parsed.get("total_chars")) is int
        and parsed["offset"] + len(content) <= parsed["total_chars"]
    )
    content = _columnar(content, window=window)
    return "\n".join(header) + "\n\n" + content


def render_result_text(text: str, *, tool_name: str = "", keep_prose_links: bool = True) -> str:
    """Render a hit-list, fetched page or same-shape record table; else ``text``.

    See the grammar above. ``text`` is the already-normalized JSON; the
    result is used only when it is a fixed point of the markdown pass, so a
    second ``normalize_tool_text`` over it changes nothing.
    """
    if (
        len(text) <= _TABLE_MAX_CHARS
        and not is_search_tool(tool_name)
        and text.lstrip()[:1] in ("[", "{")
    ):
        table = _columnar(text)
        if table != text and normalize_markdown(table, keep_prose_links=keep_prose_links) == table:
            return table
    parsed = _strict_json(text)
    if parsed is None:
        return text
    rendered = _render_search(parsed) if is_search_tool(tool_name) else None
    if rendered is None:
        rendered = _render_page(parsed)
    if rendered is None or rendered.lstrip()[:1] in ("{", "["):
        return text
    if normalize_markdown(rendered, keep_prose_links=keep_prose_links) != rendered:
        return text
    return rendered


def _normalize_once(
    text: str,
    keep_prose_links: bool,
    search_snippet_chars: int = 0,
    seen: frozenset[str] = frozenset(),
) -> str:
    head = text.lstrip()[:1]
    if head in ("{", "["):
        try:
            parsed = json.loads(
                text,
                object_pairs_hook=_pairs_without_duplicates,
                parse_float=_exact_float,
                parse_constant=_reject_constant,
            )
        except (_DuplicateKey, _LossyNumber):
            return text
        except RecursionError:
            return text
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            changed: list[bool] = []
            walked = _walk(parsed, keep_prose_links, changed)
            if search_snippet_chars > 0:
                # After the markup walk, as the replay measured it: links and
                # images leave a snippet first, so the cap keeps more words.
                walked = clip_search_hits(walked, search_snippet_chars, changed)
            # ``seen`` is empty unless the tool is a search (the caller gates).
            walked = elide_seen_snippets(walked, seen, changed)
            if not changed:
                return text  # nothing to remove: keep the server's exact bytes
            out = json.dumps(walked, ensure_ascii=False, separators=(",", ":"))
            return _LONE_SURROGATE.sub(_escape_surrogate, out)
    return normalize_markdown(text, keep_prose_links=keep_prose_links)


def normalize_tool_text(
    text: str,
    mode: str = RESULT_NORMALIZATION_DEFAULT,
    *,
    tool_name: str = "",
    search_snippet_chars: int = 0,
    seen_urls: frozenset[str] = frozenset(),
    text_rendering: bool = False,
) -> str:
    """Normalize one tool result's flattened text under ``mode``.

    ``off`` returns ``text`` unchanged (the identity, byte for byte). A JSON
    object or array is walked structurally and re-emitted compactly, but only
    when a string leaf actually changed; JSON with duplicate keys or a number
    that would not re-emit exactly is returned unchanged; anything else takes
    the markdown path. The transform is repeated to a fixed point (at most
    ``MAX_PASSES``), and an output that would not encode as UTF-8 falls back
    to ``text``.

    ``tool_name`` is the tool's bare MCP name; when it names a search
    (``is_search_tool``) and ``search_snippet_chars`` is positive, the JSON
    hit lists it returns are clipped by ``clip_search_hits`` in the same pass.
    ``off`` skips that too: it is the byte-identical escape hatch.

    ``seen_urls`` (``seen_url_key`` keys, a snapshot of the session's
    ``SeenUrlLedger``) drops the snippets of a search's hits the model was
    already shown (``elide_seen_snippets``). ``text_rendering``
    (``mcp.result_text_rendering``) renders a hit list or a fetched page as
    text after the fixed point (``render_result_text``). Both are pure
    given their inputs, so the result is still deterministic and
    ``f(f(x)) == f(x)`` for the same ``seen_urls``. The defaults here are the
    PR #4525 behaviour; the MCP manager passes the live settings.
    """
    if mode == "off" or not text:
        return text
    if mode not in RESULT_NORMALIZATION_MODES:
        raise ValueError(f"unknown result normalization mode: {mode!r}")
    keep_prose_links = mode == "prose-links"
    search = is_search_tool(tool_name)
    snippet_chars = search_snippet_chars if search else 0
    seen = seen_urls if search else frozenset()
    current = text
    for _ in range(MAX_PASSES):
        following = _normalize_once(current, keep_prose_links, snippet_chars, seen)
        if following == current:
            break
        current = following
    else:
        return text
    if text_rendering:
        # After the fixed point, never inside it: the rendered text is not
        # JSON, so a later pass takes the markdown path, and
        # ``render_result_text`` only returns a text that path leaves alone.
        current = render_result_text(
            current, tool_name=tool_name, keep_prose_links=keep_prose_links
        )
    if current is not text:
        try:
            current.encode("utf-8")
        except UnicodeEncodeError:
            return text
    return current


_SNAPSHOT_TOOL_POSITIVE_WORDS: Final = frozenset(
    {"snapshot", "tree", "dom", "a11y", "accessibility", "hierarchy"}
)

_SNAPSHOT_TOOL_EXCLUDED_WORDS: Final = frozenset(
    {
        "file",
        "files",
        "search",
        "fetch",
        "read",
        "write",
        "edit",
        "diff",
        "git",
        "repo",
        "directory",
        "dir",
        "folder",
        "fs",
        "sql",
        "query",
    }
)


def is_snapshot_tool(tool_name: str) -> bool:
    """Whether an MCP tool's BARE name marks a UI/DOM/accessibility snapshot.

    Uses the same whole-word tokenization as :func:`is_search_tool` on the bare
    server tool name (never the ``mcp__<server>_<tool>`` label) so snapshot
    line-diff elision applies to UI/DOM/a11y tree and snapshot tools while
    never touching file reads, directory/git trees, web fetches, searches, or
    database queries.
    """
    words = {word.lower() for word in _NAME_WORD.findall(tool_name)}
    if not words or (words & _SNAPSHOT_TOOL_EXCLUDED_WORDS):
        return False
    return bool(words & _SNAPSHOT_TOOL_POSITIVE_WORDS)


#: Minimum total lines required before repeated multi-line MCP snapshot text is
#: eligible for line-diff elision against prior in-context snapshots.
SNAPSHOT_DIFF_MIN_LINES = 20

#: Minimum character length required before snapshot line-diff elision applies.
SNAPSHOT_DIFF_MIN_CHARS = 1_500

#: Minimum fraction of non-empty body lines that must match prior in-context
#: snapshots before unchanged lines are collapsed.
SNAPSHOT_DIFF_MIN_OVERLAP_RATIO = 0.50

#: Minimum character savings required to emit a line-diffed snapshot instead of
#: the full text, avoiding noisy markers for negligible savings.
SNAPSHOT_DIFF_MIN_SAVED_CHARS = 800

#: Maximum number of removed lines surfaced verbatim on a pure-deletion update;
#: larger pure deletions emit the full snapshot so removals are never hidden.
SNAPSHOT_DIFF_MAX_SURFACED_REMOVALS = 10

_SNAPSHOT_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "{",
    "[",
    "<?xml",
    "<!doctype",
    "<html",
    "```",
    "~~~",
    "---",
    "diff --git",
    "@@ ",
    "url:",
)


def is_eligible_snapshot_text(text: str) -> bool:
    """Whether ``text`` is a large, non-JSON multi-line snapshot safe to line-diff.

    Deliberately excludes JSON objects/arrays, XML/HTML markup, YAML documents
    (``---``), fenced code blocks (`` ``` `` or ``~~~``, even embedded below a
    header), unified diffs, and URL-rendered web pages so structured payloads
    or source files are never corrupted.
    """
    if not text or len(text) < SNAPSHOT_DIFF_MIN_CHARS:
        return False
    stripped = text.lstrip()
    stripped_head = stripped[:16].lower()
    if any(stripped_head.startswith(prefix) for prefix in _SNAPSHOT_EXCLUDED_PREFIXES):
        return False
    # Exclude XML/HTML tags (e.g. "<div", "<svg", "<root").
    if (
        stripped.startswith("<")
        and len(stripped) > 1
        and (stripped[1].isalpha() or stripped[1] in "?!")
    ):
        return False
    lines = text.splitlines()
    if len(lines) < SNAPSHOT_DIFF_MIN_LINES:
        return False
    # Exclude texts containing fenced code blocks or YAML document markers.
    for line in lines:
        s = line.lstrip()
        if s.startswith(("```", "~~~")) or s.rstrip() == "---":
            return False
    non_empty_body = sum(1 for line in lines[1:] if line.strip())
    return non_empty_body >= 10


def snapshot_header_and_body_lines(text: str) -> tuple[str, tuple[str, ...]]:
    """Return ``(first_line, non_empty_body_lines)`` for a multi-line snapshot."""
    lines = text.splitlines()
    if not lines:
        return "", ()
    return lines[0], tuple(line for line in lines[1:] if line.strip())


def snapshot_exact_hash(text: str) -> str:
    """Exact SHA-256 hex digest of an untruncated normalized snapshot string."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


# Matches interactive screen/pixel coordinate markers in UI/accessibility tree
# snapshots (e.g. ``coords=model_visible``, ``@ (100,60)``, ``@(300, 200)``,
# ``(120, 60)``). Partial line-elision (Cases 2/3/4) is bypassed whenever a
# snapshot carries coordinates so live clickable ``(x, y)`` positions are never
# dropped when part of the UI tree mutates (consecutive exact duplicates still
# collapse via Case 1).
_SNAPSHOT_COORDINATE_RE: Final = re.compile(
    r"(?i)\bcoords\s*=|@\s*\(\s*-?\d+\s*,\s*-?\d+\s*\)|\(\s*-?\d+\s*,\s*-?\d+\s*\)"
)


def elide_unchanged_snapshot_lines(
    text: str,
    *,
    previous_header: str | None,
    previous_lines: frozenset[str],
    last_snapshot_lines: frozenset[str] | None = None,
    last_exact_hash: str | None = None,
    tool_name: str = "",
) -> tuple[str, bool]:
    """Collapse lines already shown in the immediately preceding snapshot of ``tool_name``.

    Pure and deterministic given its inputs. Returns ``(output_text, changed)``:

    * Case 1 — Emits the single-line identical-snapshot receipt ONLY when
      ``last_exact_hash`` matches ``snapshot_exact_hash(text)`` (byte-for-byte
      identical to the immediately preceding untruncated snapshot — never on
      deletions, reorders, or duplicate-count shifts).
    * Partial line-elision (Cases 2/3/4) is bypassed whenever
      ``previous_header is None or header != previous_header`` (top-level
      view/window/URL changed) OR the snapshot carries interactive coordinate
      tuples (``coords=``, ``@(x,y)``, ``(x, y)``), so live clickable
      coordinates and switched views are never partially dropped.
    * Pure reorders (same line set in different order) return ``(text, False)``
      so order changes are never hidden.
    * Pure deletions (zero added lines, some lines removed from
      ``last_snapshot_lines``) surface the exact removed lines when at most
      :data:`SNAPSHOT_DIFF_MAX_SURFACED_REMOVALS` disappeared and savings reach
      :data:`SNAPSHOT_DIFF_MIN_SAVED_CHARS`; otherwise return ``(text, False)``.
    * Mixed updates on non-coordinate, same-header snapshots with ``>= 50%``
      overlap and ``>= 800`` chars saved keep the header and every new/changed
      line in order, collapse runs of unchanged lines, and note any
      removed-line count when lines disappeared.
    """
    if not previous_lines or not is_eligible_snapshot_text(text):
        return text, False
    lines = text.splitlines()
    header = lines[0]
    body = lines[1:]
    non_empty = [line for line in body if line.strip()]
    if not non_empty:
        return text, False

    label = f"{tool_name} " if tool_name else ""
    # 1. Exact byte-for-byte match against immediately previous untruncated snapshot.
    if last_exact_hash is not None and snapshot_exact_hash(text) == last_exact_hash:
        receipt = (
            f"[Unchanged snapshot: identical to previous {label}result in context "
            f"({len(non_empty)} lines omitted)]"
        )
        if len(text) - len(receipt) >= SNAPSHOT_DIFF_MIN_SAVED_CHARS:
            return receipt, True
        return text, False

    # Bypass partial line-elision whenever the top-level view header changed or
    # the snapshot carries interactive coordinates (dropping unchanged UI-tree
    # lines with clickable (x, y) positions blinds GUI actions).
    if previous_header is None or header != previous_header:
        return text, False
    if _SNAPSHOT_COORDINATE_RE.search(text) is not None:
        return text, False

    matched = sum(1 for line in non_empty if line in previous_lines)
    if matched / len(non_empty) < SNAPSHOT_DIFF_MIN_OVERLAP_RATIO:
        return text, False

    current_set = frozenset(non_empty)
    added_count = sum(1 for line in non_empty if line not in previous_lines)
    removed_lines: list[str] = (
        sorted(last_snapshot_lines - current_set) if last_snapshot_lines is not None else []
    )

    # 2. Pure reorder or duplicate-count shift (no new lines, no removed lines):
    # keep full snapshot so ordering/multiplicity changes are never hidden.
    if added_count == 0 and not removed_lines:
        return text, False

    # 3. Pure deletion (no new lines, lines disappeared since immediately previous snapshot):
    # surface the removed lines explicitly when small; otherwise emit full snapshot.
    if added_count == 0 and removed_lines:
        if len(removed_lines) > SNAPSHOT_DIFF_MAX_SURFACED_REMOVALS:
            return text, False
        plural = "s" if len(removed_lines) != 1 else ""
        out_lines = [
            header,
            f"[Snapshot updated: {len(removed_lines)} line{plural} removed since previous "
            f"{label}snapshot; {len(non_empty)} remaining lines unchanged in context]",
            *[f"- {removed}" for removed in removed_lines],
        ]
        candidate = "\n".join(out_lines)
        if len(text) - len(candidate) >= SNAPSHOT_DIFF_MIN_SAVED_CHARS:
            return candidate, True
        return text, False

    # 4. Mixed update (new/changed lines present alongside unchanged lines).
    out_lines = [header]
    omitted_run = 0
    for line in body:
        if not line.strip():
            if omitted_run == 0 and len(out_lines) > 1 and out_lines[-1] != "":
                out_lines.append("")
            continue
        if line in previous_lines:
            omitted_run += 1
            continue
        if omitted_run > 0:
            plural = "s" if omitted_run != 1 else ""
            out_lines.append(
                f"[... {omitted_run} unchanged line{plural} "
                f"from previous {label}snapshot omitted ...]"
            )
            omitted_run = 0
        out_lines.append(line)
    if omitted_run > 0:
        plural = "s" if omitted_run != 1 else ""
        out_lines.append(
            f"[... {omitted_run} unchanged line{plural} "
            f"from previous {label}snapshot omitted ...]"
        )
    if removed_lines:
        plural = "s" if len(removed_lines) != 1 else ""
        out_lines.append(
            f"[Note: {len(removed_lines)} line{plural} from previous "
            f"{label}snapshot no longer present]"
        )

    candidate = "\n".join(out_lines)
    if len(text) - len(candidate) < SNAPSHOT_DIFF_MIN_SAVED_CHARS:
        return text, False
    return candidate, True


# ---------------------------------------------------------------------------
# Terminal output hygiene (ANSI escape stripping + CR progress-bar collapse)
# ---------------------------------------------------------------------------

# Strip properly terminated single-line 7-bit/8-bit OSC/DCS/SOS/PM/APC
# sequences, 7-bit/8-bit CSI sequences, charset designators, and lone two-byte
# ESC sequences without touching printable text, tabs, ordinary CRLF line
# endings, or subsequent lines after a truncated/unterminated sequence or stray
# UTF-8 C1 character.
_TERMINAL_ESCAPE_RE: Final = re.compile(
    r"\x1b[\]PX^_][^\x07\x1b\r\n]*(?:\x07|\x1b\\)"
    r"|[\x9d\x90\x98\x9e\x9f][^\x07\x1b\x9c\x9d\x90\x98\x9e\x9f\r\n]*(?:\x07|\x9c|\x1b\\)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*$"
    r"|\x1b[ -/]+[0-~]"
    r"|\x1b[@-Z\\-_]"
    r"|\x1b$"
)


#: Consecutive identical non-empty lines threshold for terminal noise collapse.
#: Runs of 4+ identical lines (e.g., repeated GTK/DBus/ffmpeg/build warnings)
#: collapse their middle occurrences into one marker line while keeping 1-3
#: line repeats (structured code/diffs/tables) byte-identical.
_REPEATED_LINE_RUN_THRESHOLD: Final = 4


def _collapse_repeated_lines(text: str) -> str:
    """Collapse runs of 4+ consecutive identical non-empty lines deterministically.

    Keeps the first line verbatim and replaces the remaining ``count - 1``
    identical copies with ``[... N repeated lines omitted ...]``. Blank lines
    and existing omission markers are left untouched so the function is strictly
    idempotent and preserves formatting/structure.
    """
    if "\n" not in text:
        return text
    lines = text.split("\n")
    if len(lines) < _REPEATED_LINE_RUN_THRESHOLD:
        return text
    out: list[str] = []
    changed = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or (
            stripped.startswith("[... ") and stripped.endswith(" repeated lines omitted ...]")
        ):
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run_len = j - i
        if run_len >= _REPEATED_LINE_RUN_THRESHOLD:
            out.append(line)
            out.append(f"[... {run_len - 1} repeated lines omitted ...]")
            changed = True
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out) if changed else text


def clean_terminal_output(text: str) -> str:
    """Strip ANSI escape noise, collapse CR progress bars and 4+ repeated lines.

    Pure, deterministic, and idempotent. Normal lines without escape bytes,
    internal ``\\r`` overwrites, or 4+ consecutive identical lines (including
    ordinary ``\\r\\n`` CRLF line endings) are returned unchanged so source
    code, diffs, and logs stay byte-identical while progress bars and
    repetitive warning spam stop bloating cached tool results.
    """
    if not text:
        return text

    cleaned = text
    if "\x1b" in cleaned or not cleaned.isascii():
        cleaned = _TERMINAL_ESCAPE_RE.sub("", cleaned)

    if "\r" in cleaned:
        lines = cleaned.split("\n")
        last_idx = len(lines) - 1
        out_lines: list[str] = []
        changed = False
        for idx, line in enumerate(lines):
            if "\r" not in line:
                out_lines.append(line)
                continue
            # Only a trailing ``\r`` immediately preceding ``\n`` is a CRLF line ending;
            # a bare trailing ``\r`` on the final line is a progress-bar carriage return.
            had_crlf = idx < last_idx and line.endswith("\r")
            body = line[:-1] if had_crlf else line
            if "\r" not in body:
                out_lines.append(line)
                continue
            # Internal CR overwrites: keep the final non-empty frame (or empty if
            # every segment was cleared), matching what a real terminal displays.
            segments = body.split("\r")
            kept = ""
            for seg in reversed(segments):
                if seg:
                    kept = seg
                    break
            out_lines.append(f"{kept}\r" if had_crlf else kept)
            changed = True
        if changed:
            cleaned = "\n".join(out_lines)

    return _collapse_repeated_lines(cleaned)
