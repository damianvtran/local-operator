"""Model-facing ``web_fetch`` tool and the shared fetch orchestration.

:func:`run_fetch` is the ONE engine both doorways use — the ``web_fetch`` tool
and the ``read <url>`` sugar in :mod:`local_operator.tools.builtin` — so they
cannot drift into two pipelines. It wraps :class:`WebFetchService` with the
spill + cache layer:

- Full rendered content is written to the EXISTING spill store, exactly like any
  other oversized tool output, so the agent expands it through ``read`` with a
  range or ``?q=`` — no new expansion path, no new URL convention.
- A metadata-only URL cache points at that spill entry and self-checks against
  it (``stat``), so a cache hit within TTL returns with zero network calls and
  NEVER hands back a handle the spill store has already evicted.

The model-facing text is a bounded PREVIEW; the whole page lives behind the
``spill://`` handle. ``details`` never reaches the provider, so it costs no
tokens while still driving the TUI card and the transcript.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING, Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.config import ConfigManager
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.paths import config_dir
from local_operator.tools.builtin import (
    TOOL_OUTPUT_LIMIT_CHARS,
    _elide_inline,
    _spill_footer,
    result_inline_limit,
    spill_truncate,
    spills_readable,
    unrouted_truncate,
    validation_error_result,
)
from local_operator.tools.confinement import confinement_of
from local_operator.tools.spill import get_store
from local_operator.web_fetch.failure import (
    attempt_summary,
    block_lead,
    retry_after_note,
)
from local_operator.web_fetch.models import FetchResult
from local_operator.web_fetch.passages import select_passages
from local_operator.web_fetch.service import (
    CacheEntry,
    FetchError,
    WebFetchService,
    cache_variant,
    coerce_fetch_settings,
    load_fetch_settings,
    normalize_url,
    read_cache_entry,
    write_cache_entry,
)

if TYPE_CHECKING:
    from local_operator.web_fetch.photos import PhotoRequest


#: The description the model reads. Points explicitly at ``web_fetch``/``read
#: <url>`` as the headless-safe verbs and reserves ``browser`` for the cases only
#: a real logged-in/JS session can serve — the whole reason this tool exists.
_DESCRIPTION = (
    "Fetch HTTP(S) pages/files. Preview + `spill://` handle; expand via `read` "
    "with a line range or `?q=<regex>`. HTML→markdown, formatted JSON, plain text, "
    "type/size for binaries. Ordinary reads within TTL use cache. Prefer this or "
    "`read <url>` in headless, subagent and server contexts; use `browser` only "
    "for a logged-in session or "
    # Every sentence here is billed on EVERY turn of every session, and
    # `scripts/bench_context_budget.py` leaves only a few dozen tokens of
    # headroom. The retry/block sentence says only what the agent cannot work
    # out from the result itself — that retries already happened, so a blocked
    # result is final. The last two sentences are the research-speed steer: a
    # `query` puts the answer in the first preview instead of a `read spill://`
    # round trip, and batching turns N sequential model turns into one.
    "JavaScript rendering. Transient failures retry automatically; if blocked, "
    "take the named next step. Pass `query` for specifics. Batch several "
    "fetches/searches in one turn — they run in parallel."
)


class WebFetchParams(BaseModel):
    """Arguments accepted by the built-in fetch tool."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="Absolute http:// or https:// URL to fetch.", min_length=1)
    # Terse on purpose: this description is billed on every turn of every
    # session. It must say only what changes the model's behaviour — that an
    # oversized page answers with the matching passages instead of its ends.
    query: str | None = Field(
        default=None,
        max_length=500,
        description=(
            "What you need from the page; a page too long to show whole then "
            "previews its best-matching passages, not just its start and end."
        ),
    )
    photo: str = Field(
        default="",
        description=(
            "Show item photo when citing [name](url): 'auto' or direct HTTPS image URL "
            "(skips page unless query/raw)."
        ),
    )
    raw: bool = Field(
        default=False,
        description=(
            "Return the source verbatim (no HTML→markdown rendering, no JSON pretty-print)."
        ),
    )
    max_bytes: int | None = Field(
        default=None,
        ge=1,
        description="Override the configured download ceiling for this call.",
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Override the configured request timeout for this call.",
    )
    refresh: bool = Field(
        default=False,
        description="Bypass the cache and force a fresh network fetch.",
    )


def _result(
    tool_call_id: str,
    tool_name: str,
    text: str,
    *,
    error: bool = False,
    details: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        content=[TextContent(text=text)],
        details=details,
        is_error=error,
    )


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)


# Human-readable reason phrases for the statuses an agent most often hits on a
# bot-walled or broken page. Not exhaustive — an unlisted code falls back to a
# generic phrase — but the common blockers (403/429) and misses (404/5xx) get a
# name so the lead line reads as prose, not just a number.
_STATUS_REASONS: dict[int, str] = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    410: "Gone",
    429: "Too Many Requests",
    451: "Unavailable For Legal Reasons",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
}


def _status_reason(status: int) -> str:
    """A short reason phrase for ``status`` (``"Forbidden"``), or a class name."""
    if status in _STATUS_REASONS:
        return _STATUS_REASONS[status]
    if 400 <= status < 500:
        return "Client Error"
    if 500 <= status < 600:
        return "Server Error"
    if 300 <= status < 400:
        return "Redirect"
    return "Unexpected Status"


def _header_line(result_like: dict[str, Any]) -> str:
    """The status line that leads a fetch preview.

    A 2xx leads with a compact ``[200] url`` + metadata line. A NON-2xx leads
    with an UNMISSABLE warning line (F1): live dogfooding showed bot-walled sites
    (Reddit/TripAdvisor 403s) whose block-page body rendered as if it were the
    requested content, and a benign ``[HTTP 403]`` lead was too easy for an agent
    to skim past. The warning states plainly that this is an error/block page, not
    the page content, so the agent's own judgement has a reliable signal. The
    rendered body still follows (it can carry a useful message) but the lead makes
    clear it is the error RESPONSE body, never the requested content.

    A CONFIRMED block refines that lead with the reason (``blocked by Akamai bot
    protection``) instead of the generic error/block wording, because "this is a
    bot wall, and another fetch will not clear it" and "this page is missing" are
    different facts with different next steps. An UNSIGNED refusal keeps the
    generic wording: claiming bot protection we did not detect would send the
    agent to `browser` when it should be asking the user for access.
    """
    status = int(result_like["status"])
    final = result_like["final_url"]
    ctype = result_like["content_type"]
    method = result_like["render_method"]
    cache = result_like["cache"]
    tail = f"{method} · {ctype} · cache {cache}"
    # The attempt count rides in the meta line so a 2.4 s fetch that used to look
    # like a slow network now reads as what it was. Only when it is not 1: a
    # single attempt is the norm and says nothing.
    attempts = result_like.get("attempts")
    if isinstance(attempts, int) and attempts > 1:
        profiles = result_like.get("profiles")
        summary = attempt_summary(attempts, profiles if isinstance(profiles, list) else ())
        if summary:
            tail += f" · {summary}"
    if 200 <= status < 300:
        quality = " · sparse/JS-gated (try `browser`)" if result_like.get("low_quality") else ""
        return f"[{status}] {final}\n{tail}{quality}"
    if result_like.get("failure_kind") == "blocked":
        # The reason clause is IMPORTED, not re-typed: this line, the TUI card's
        # danger row and the tests that pin both must not be able to drift into
        # three opinions about the same refusal (review round 1, R5).
        vendor = str(result_like["block_vendor"]) if result_like.get("block_vendor") else None
        warn = f"⚠ HTTP {status} {_status_reason(status)} — {block_lead(vendor)}. {final}"
        # NO "the body below is the error response" note for this class: the
        # body below is no longer the origin's response at all, it is our own
        # statement of what happened plus the next step (the challenge markup is
        # dropped). Keeping the note would describe the wrong thing.
        return f"{warn}\n{tail}"
    warn = (
        f"⚠ HTTP {status} {_status_reason(status)} — this is an error/block page, "
        f"not page content. {final}"
    )
    # §3.4: a Retry-After too long to sleep on is REPORTED, not obeyed — and
    # reporting it only in ``details`` reaches nothing, because the agent reads
    # this text. ``describe`` would say the same thing, but it is only reached
    # for a class with no response at all; a 429 or a 5xx HAS a response, so its
    # lead is built here and this is where the number has to land.
    #
    # Gated on the VALUE, not on a failure kind (R2-2, wording corrected in R3-2):
    # ``failure.classify_response`` parses the header for the whole retryable
    # ``server`` class — 500/502/503/504 and any other 5xx — as well as for
    # ``ratelimit`` (429), and those are the only two returns that KEEP the value.
    # A 4xx other than 429 is classified ``client`` without it even when the
    # origin sent one, so a client-class failure can never reach this branch. The
    # old gate silently dropped a 503's interval — ``details`` had it, the text the
    # agent reads did not — which is why the condition reads the value.
    retry_after = result_like.get("retry_after_s")
    if isinstance(retry_after, (int, float)):
        # AFTER the parenthetical, so the card's header strip still recognises the
        # header block it removes (lead + meta + note) and leaves this sentence
        # where a reader looks for it: in the body, as the reason the call stopped.
        return (
            f"{warn}\n{tail}\n(The body below is the error response, not the requested page.)\n"
            f"{retry_after_note(float(retry_after))}"
        )
    return f"{warn}\n{tail}\n(The body below is the error response, not the requested page.)"


#: Room the lead (title + opening lines) of a query preview may take. Enough
#: for a title, a breadcrumb and the first sentence — the orientation a reader
#: needs to trust the passages below came from the page they asked for — and
#: small enough to leave the bulk of the budget to the passages themselves.
_QUERY_LEAD_CHARS = 700

#: Rendered methods whose content is prose/markdown a passage ranker can
#: chunk. JSON keeps the structured head+tail elision (a passage cut out of a
#: JSON document is not JSON), and a binary notice has nothing to rank.
_RANKABLE_METHODS = frozenset({"markdownify", "stdlib", "text"})


def _lead_lines(lines: list[str], budget: int) -> tuple[int, str]:
    """``(last_line, text)`` of the page's opening lines within ``budget``.

    Whole lines only, so the lead's label names a range a ``read`` returns
    verbatim. A first line longer than the budget is clipped and marked; the
    lead then claims line 1 so no passage repeats it.
    """
    taken: list[str] = []
    size = 0
    for line in lines:
        if size + len(line) + 1 > budget:
            break
        taken.append(line)
        size += len(line) + 1
    if not taken and lines:
        return 1, lines[0][: budget - 1] + "…"
    # Trailing blank lines are noise in a 700-char window; drop them from the
    # shown text but keep the range honest by ending it on the last shown line.
    while taken and not taken[-1].strip():
        taken.pop()
    return len(taken), "\n".join(taken)


def _query_preview(
    header: str, query: str, handle: str, limit: int, *, routed: bool = True
) -> tuple[str, dict[str, Any]] | None:
    """A passage preview of the spilled entry ``handle`` for ``query``.

    ``None`` when the entry cannot be read back or no passage matches; the
    caller then keeps the head/tail preview. Ranks the STORED lines (what
    ``read spill://<h> range=`` serves), never the pre-spill string, so every
    ``lines a-b`` label resolves to exactly the text shown — span stripping and
    the per-entry clip change coordinates, and the stored copy is the only
    space the model can address. The whole preview, header and footer
    included, stays within ``limit`` so asking for passages never costs more
    context than not asking.

    ``routed=False`` is a session without ``read``: the SAME passages, with the
    spill footer and the ``read(path=…?q=…)`` "more matches" hint left out,
    because neither names a call that session can make. The ranking itself
    still pages the stored copy, which is why ``spill_truncate`` keeps storing
    for those sessions (agent review round 1, R2).
    """
    store = get_store()
    meta = store.stat(handle)
    read = store.read_lines(handle, 1, None)
    if meta is None or read is None:
        return None
    lines, total = read
    if total < 3:
        # One unbroken line (minified text): there is no line space for the
        # labels to point into, so a passage preview could not be addressed.
        return None
    lead_end, lead_text = _lead_lines(lines, _QUERY_LEAD_CHARS)
    footer = _spill_footer(meta, ("lines", lead_end + 1, total)) if routed else ""
    framing = f"{header}\n\n[lines 1-{lead_end} of {total}]\n{lead_text}\n"
    # Reserve the more-matches hint line (~170 chars with a long regex) and a
    # label + separator per passage (~60 each, six at most) out of the budget.
    budget = limit - len(framing) - len(footer) - 170 - 6 * 60
    if budget < 400:
        return None
    selection = select_passages(lines, query, budget=budget, skip_through=lead_end)
    if selection is None:
        return None
    parts = [framing]
    for passage in selection.passages:
        if passage.excerpt:
            label = f"[line {passage.start}, excerpt"
        else:
            label = f"[lines {passage.start}-{passage.end}"
        first_line = lines[passage.start - 1].lstrip()
        if passage.heading and not first_line.startswith("#"):
            label += f" · § {passage.heading[:60]}"
        parts.append(f"\n{label}]\n{passage.text}\n")
    if selection.more and routed:
        noun = "passage matches" if selection.more == 1 else "passages match"
        parts.append(
            f'\n[{selection.more} more {noun} — read(path="{handle}?q={selection.search_hint}")]'
        )
    preview = "".join(parts).rstrip("\n") + "\n" + footer
    if len(preview) > limit:
        # The reservations above are estimates; the limit is the contract. A
        # preview that would overshoot falls back to head/tail rather than
        # make asking for passages cost more context than not asking.
        return None
    details = {
        "query_passages": [[p.start, p.end] for p in selection.passages],
        "query_more": selection.more,
    }
    return preview, details


_PHOTO_READY = "Photo ready; cite the exact source URL to show it."


def _shape_from_content(
    result_like: dict[str, Any],
    content: str,
    tool_name: str,
    context: ToolContext | None,
    variant: str | None = None,
    query: str | None = None,
    photo: PhotoRequest | None = None,
) -> tuple[str, dict[str, Any], str | None]:
    """Build ``(preview_text, details, spill_handle)`` from full ``content``.

    Two jobs kept deliberately distinct:

    - **Display shape** via :func:`spill_truncate` — the same footer, handle, and
      expansion path any oversized tool output gets. Content under the budget is
      returned inline with no footer (spill_truncate no-ops).
    - **A cache handle for EVERY fetch.** The full content is ALSO written to the
      store unconditionally, so even a small page that renders inline still has a
      stable ``spill://`` handle the URL cache can point at — otherwise re-reading
      a small page would always miss the cache and hit the network, defeating
      requirement #3. The store is content-addressed, so this write is idempotent
      and costs one entry, not a duplicate per fetch.

    - **A query reshapes only the oversized case.** With ``query`` set and an
      oversized prose/markdown page, the preview is the page lead plus the
      passages that best match (see :func:`_query_preview`); no match falls
      back to the head/tail preview and says so. Inline-sized pages, JSON and
      binary results ignore the query, and no query is byte-identical to the
      shape that shipped before it existed.

    The returned handle is the cache pointer (``None`` only when the store could
    not accept the content, e.g. a read-only config dir — then caching is simply
    skipped rather than pointing at nothing).
    """
    header = _header_line(result_like)
    if photo is not None:
        # Keep the normal status/meta lines first for structured tool cards,
        # and account for this hint when budgeting a passage preview.
        header += "\n" + (_PHOTO_READY if photo.image else "Photo unavailable.")
    # Without ``read`` the spill handle is unreachable to the MODEL, so the page
    # is inlined up to the larger bound (``result_inline_limit``) with no route
    # named. The page is still stored, so a ``query`` below ranks passages from
    # it in every session; only the footer and the ``read`` hint are withheld.
    wants_passages = (
        bool(query and query.strip()) and result_like.get("render_method") in _RANKABLE_METHODS
    )
    # Ranking is harness-side, so read reachability must not change when it
    # starts. Keep the larger no-read inline allowance only for plain fetches.
    inline_limit = TOOL_OUTPUT_LIMIT_CHARS if wants_passages else result_inline_limit(context)
    body, spill_details = spill_truncate(content, tool_name, context, inline_limit)
    preview = f"{header}\n\n{body}" if body else header
    details = dict(result_like)
    if wants_passages and spill_details is not None:
        shaped = _query_preview(
            header,
            str(query),
            spill_details["spill"]["handle"],
            TOOL_OUTPUT_LIMIT_CHARS,
            routed=spills_readable(context),
        )
        if shaped is not None:
            preview, query_details = shaped
            details.update(query_details)
        else:
            # Say WHY the middle is missing: without this the model cannot tell
            # "nothing matched" from "the query was ignored", and would retry
            # the same query instead of searching the handle with a regex.
            # The notice is ADDED framing, so the body must give that room
            # back: appending it to the already-truncated head/tail body would
            # push the query fallback past the preview cap the no-query shape
            # is sized to. Re-elide the content under limit - header - notice;
            # the no-query path above is untouched (byte-identical by pin).
            notice = "[No passage matched the query; showing the start and end.]"
            if not spills_readable(context):
                # No route to page, so no footer and nothing for the passes
                # below to fit around: the notice plus the head/tail at this
                # session's own inline bound, the no-query shape it would have
                # had (``result_inline_limit``) with the notice making room.
                budget = result_inline_limit(context) - len(header) - 2 - len(notice) - 1
                preview = f"{header}\n\n{notice}\n{unrouted_truncate(content, max(0, budget))}"
            else:
                meta = get_store().stat(spill_details["spill"]["handle"])
                # Two passes, mirroring _elide_inline: the footer's suggested range
                # depends on where the body was clipped, which depends on the
                # footer's length. Pass one learns the real footer size, pass two
                # sizes the body against it, so the assembled preview fits the cap
                # by construction rather than by a guard that cuts the footer off.
                budget = TOOL_OUTPUT_LIMIT_CHARS - len(header) - 2 - len(notice) - 1
                fallback_body, span = _elide_inline(content, max(0, budget))
                footer = _spill_footer(meta, span) if meta is not None else ""
                fallback_body, span = _elide_inline(content, max(0, budget - len(footer)))
                footer = _spill_footer(meta, span) if meta is not None else ""
                preview = f"{header}\n\n{notice}\n{fallback_body}{footer}"
                if len(preview) > TOOL_OUTPUT_LIMIT_CHARS:
                    # The notice is framing the no-query shape does not have, and
                    # the header can itself be enormous (a multi-kilobyte URL),
                    # which no framing can fix. Try in order of preference: the
                    # notice + re-elided body, notice + the page's own head/tail
                    # body, then the head/tail body alone. All three carry the
                    # spill footer, i.e. the handle; only if none fits (the header
                    # alone is already over the cap) is a content slice used, and
                    # that slice still ends with the footer. A preview without the
                    # handle cannot be expanded at all, which is worse than
                    # exceeding the cap by the length of the header.
                    candidates = (
                        f"{header}\n\n{notice}\n{body}",
                        f"{header}\n\n{body}",
                    )
                    preview = next(
                        (text for text in candidates if len(text) <= TOOL_OUTPUT_LIMIT_CHARS),
                        "",
                    )
                    if not preview:
                        footer_text = _spill_footer(meta) if meta is not None else ""
                        keep = TOOL_OUTPUT_LIMIT_CHARS - len(header) - 2 - len(footer_text)
                        preview = f"{header}\n\n{content[: max(0, keep)]}{footer_text}"
            details["query_passages"] = []
    # A re-fetch of the same URL in the same rendition supersedes this result:
    # both describe the live state of one resource. Scoped by ``cache_variant``
    # for the same reason the cache is -- a raw fetch and a rendered fetch of
    # one URL are different answers, and a byte-capped one is not the full
    # body, so neither may blank the other.
    url_for_key = result_like.get("final_url") or result_like.get("url")
    if isinstance(url_for_key, str) and url_for_key and variant:
        details["supersede_key"] = f"{url_for_key}\x00{variant}"
    details["lines"] = content.count("\n") + 1 if content else 0
    details["preview_chars"] = len(preview)
    if spill_details is not None:
        # Oversized: spill_truncate already wrote it and gave us the handle.
        details.update(spill_details)
        handle = spill_details["spill"].get("handle")
        return preview, details, handle
    # Small enough to show inline, but still persist it so the URL cache has a
    # handle to point at. Best-effort: a failed store write just means no cache.
    meta = get_store().write(
        content, tool_name=tool_name, session_id=(context.session_id if context else "") or ""
    )
    return preview, details, (meta.handle if meta is not None else None)


def _cache_hit_result(
    entry: CacheEntry,
    ttl_seconds: int,
    tool_name: str,
    context: ToolContext | None,
    variant: str | None = None,
    query: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Rebuild a result from a cache entry, or ``None`` when the hit is unusable.

    A hit is usable only when it is within TTL AND its spill entry still stats —
    the coupling that guarantees the cache never returns a dead handle (design
    §8). A stale or spill-evicted entry returns ``None`` so the caller falls
    through to a fresh network fetch.
    """
    if ttl_seconds <= 0:
        return None
    age_ms = _now_ms() - entry.fetched_at_ms
    if age_ms > ttl_seconds * 1000:
        return None
    store = get_store()
    meta = store.stat(entry.spill_handle) if entry.spill_handle else None
    if meta is None:
        # The spill entry was evicted under its own LRU: treat as a miss rather
        # than hand back a handle that resolves to nothing.
        return None
    read = store.read_lines(entry.spill_handle, 1, None)
    if read is None:
        return None
    content = "\n".join(read[0])
    # Only 2xx responses are ever cached (M4), so a cache hit is always a
    # success — but carry the explicit ok/http_error flags anyway so the card
    # branches identically on cached and fresh results.
    http_ok = 200 <= entry.status < 300
    result_like = {
        "url": entry.url,
        "final_url": entry.final_url,
        "status": entry.status,
        "content_type": entry.content_type,
        "render_method": entry.render_method,
        "bytes": meta.bytes,
        "complete": entry.complete,
        "low_quality": entry.low_quality,
        "cache": "hit",
        "ok": http_ok,
        "http_error": not http_ok,
        # Truthfully zero: a cache hit made no network attempt at all. The other
        # diagnostic keys are absent rather than zero/None because a cached entry
        # records no failure to describe.
        "attempts": 0,
        # …and for the same reason NO profiles: ``profiles`` names the identities
        # that made the requests, and a hit made none. Leaving the model's default
        # (``["default"]``) in place would report a request identity for a call
        # that never opened a socket (review round 1, N3).
        "profiles": [],
    }
    # Same declared supersede key as a fresh fetch: a cached re-read describes
    # the same resource, so it must group with the fresh ones rather than
    # escaping the supersede pass for having been served from cache.
    # The query re-shapes the CACHED content: it is a view over the page, not
    # part of the page, so it never enters the cache variant and a second
    # question about the same page costs no network call.
    preview, details, _handle = _shape_from_content(
        result_like, content, tool_name, context, variant=variant, query=query
    )
    return preview, details


async def _fetch_or_abort(coro, signal: AbortSignal | None):
    """Race a fetch coroutine against the abort signal (mirrors web_search).

    A fetch is network-bound and must be abortable for steering. The coroutine
    is owned and reaped on every exit so a redirect chain cannot continue
    detached from its cancelled tool call.
    """
    if signal is None:
        return await coro
    if signal.aborted:
        if inspect.iscoroutine(coro):
            coro.close()
        raise asyncio.CancelledError(signal.reason or "aborted")
    fetch_task = asyncio.create_task(coro)
    abort_task = asyncio.create_task(signal.wait())
    try:
        done, _pending = await asyncio.wait(
            {fetch_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if abort_task in done:
            raise asyncio.CancelledError(signal.reason or "aborted")
        return await fetch_task
    finally:
        for task in (fetch_task, abort_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(fetch_task, abort_task, return_exceptions=True)


#: The refusal a call gets while ``web_fetch.enabled`` is false. Returned
#: through ``run_fetch`` so ``web_fetch`` and ``read <url>`` refuse with one
#: sentence, naming the key and the page that flips it.
#
# Names the KEY without its VALUE (design round 1, D4). The key is what the
# user greps for in ``config.yml`` and it is what distinguishes a policy
# refusal from a provider outage; ``: false`` only restates the condition the
# user is already living through, and being hardcoded rather than read from the
# value that triggered the refusal, it is the one fragment that can go stale.
WEB_FETCH_DISABLED_MESSAGE = (
    "web_fetch is disabled by config (web_fetch.enabled) — " "turn it on in /settings › Web tools"
)


async def run_fetch(
    url: str,
    *,
    tool_name: str,
    raw: bool = False,
    max_bytes: int | None = None,
    timeout_seconds: float | None = None,
    refresh: bool = False,
    context: ToolContext | None = None,
    signal: AbortSignal | None = None,
    transport: Any = None,
    query: str | None = None,
    photo: PhotoRequest | None = None,
) -> tuple[str, dict[str, Any], bool]:
    """Fetch → (cache lookup | network) → spill → cache. The shared engine.

    Returns ``(preview_text, details, is_error)``. Both ``web_fetch`` and the
    ``read <url>`` sugar call this so they return the identical shape; the caller
    only decides the ``tool_name`` recorded on the result and the card.
    """
    # A confined session refuses BEFORE the setting checks, the cache lookup
    # and any service construction: the fetch is made from this process (no
    # child for the kernel to hold), so it is refused outright -- and the
    # refusal is deliberately not skippable via a warm cache entry, because a
    # cache hit would still deliver host-fetched content into the episode, a
    # reach of the same kind with less of the trace. ONE check here covers
    # both spellings (``web_fetch`` and the ``read <url>`` sugar), which is
    # why it lives in the shared engine rather than at either edge.
    confinement = confinement_of(context)
    if confinement is not None:
        return confinement.network_refusal(tool_name), {}, True
    manager = ConfigManager(config_dir())
    settings = load_fetch_settings(manager)
    # The master switch is re-checked PER CALL, not only at inventory build.
    # ``web_fetch.enabled`` is LIVE: a top-level session drops the tool from
    # its schema at the next turn boundary, but a call the model already
    # emitted, a subagent's spawn-time inventory, and — the case that made
    # this line necessary — the ``read <url>`` sugar all reach this engine
    # with no createIf gate in front of them. "Disabled" now means no fetching
    # through any spelling; before, ``read https://…`` fetched regardless.
    if not settings.enabled:
        # NO details mapping (UX round 1, U3). ``tool_card`` turns any details
        # carrying a ``url`` into a row reading ``Fetched: <url> · cache miss``,
        # so the refusal card told the user a request had gone out and
        # something downstream had refused it — for a call that never opened a
        # connection. That misreport matters most on exactly this key:
        # ``web_fetch.enabled: false`` is the switch a privacy- or
        # airgap-minded user flips, and the card claimed the URL was fetched.
        # ``web_search``'s refusal already returns no details and reads
        # correctly; this matches it, so the card shows the refusal sentence
        # and nothing else.
        return WEB_FETCH_DISABLED_MESSAGE, {}, True

    try:
        normalized = normalize_url(url)
    except (FetchError, ValueError) as error:
        return str(error), {"url": url, "cache": "miss"}, True

    # The cache key folds in the render-affecting params (M3): a raw fetch and a
    # rendered fetch of the same URL are different renditions and must not share
    # an entry, and a byte-capped fetch must not satisfy a full-ceiling request.
    base_variant = cache_variant(raw=raw, max_bytes=max_bytes)
    variant = base_variant
    # Configuration changes can alter the actual ceiling, rendition or trust
    # policy even when the call arguments are unchanged. Never reuse a private
    # fetch after private access is disabled, or a truncated old default after
    # the configured ceiling grows.
    variant += (
        f"|ceiling={settings.max_bytes}|private={int(settings.allow_private)}"
        f"|enrich={int(settings.enrich)}|render={settings.render_backend}"
    )

    # Cache lookup first (unless refreshing). A hit that still stats against the
    # spill store returns with zero network calls (requirement #3 / test 8).
    # Rendered spill text has neither the original head nor any image bytes.
    if photo is None and not refresh and settings.cache_ttl_seconds > 0:
        entry = read_cache_entry(normalized, variant)
        if entry is not None:
            hit = _cache_hit_result(
                entry,
                settings.cache_ttl_seconds,
                tool_name,
                context,
                variant=base_variant,
                query=query,
            )
            if hit is not None:
                preview, details = hit
                return preview, details, False

    # ``transport`` is a TEST-ONLY seam (httpx MockTransport): production callers
    # leave it None and the service opens real connections. Mirrors the
    # injectable transport WebSearchService uses for deterministic provider tests.
    io = context.web_io if context is not None else None

    async def fetch() -> FetchResult | None:
        if photo is not None:
            return await photo.fetch(
                normalized,
                settings,
                raw=raw,
                query=query,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
                transport=transport,
            )
        service = WebFetchService(settings, transport=transport, io=io)
        return await service.fetch(
            normalized, raw=raw, max_bytes=max_bytes, timeout_seconds=timeout_seconds
        )

    try:
        # A refresh promises a new request, so it does not join an earlier
        # in-flight read. Normal duplicate reads share bytes/rendering while
        # retaining each subscriber's own abort and result/spill metadata.
        work = (
            io.singleflight(
                (
                    "fetch",
                    normalized,
                    settings.model_dump_json(),
                    raw,
                    max_bytes,
                    timeout_seconds,
                    id(transport),
                ),
                fetch,
            )
            if io is not None and not refresh and photo is None
            else fetch()
        )
        result: FetchResult | None = await _fetch_or_abort(work, signal)
        if result is None:
            # A URL in details makes the card report a page fetch, even if
            # only the direct image was requested.
            return f"{_PHOTO_READY} Source page not read.", {}, False
    except asyncio.CancelledError:
        if photo is not None:
            # A direct image may have completed before the requested page did.
            photo.image = None
        return "web_fetch aborted.", {"url": normalized, "cache": "miss"}, True
    except FetchError as error:
        # A TERMINAL failure (no response ever arrived) still carries what it
        # knows: the class says whether another try could help, and a blocked
        # stall names `browser` as the next step. Without this the card and the
        # transcript show a bare sentence for exactly the failures that most
        # need explaining.
        details: dict[str, Any] = {"url": normalized, "cache": "miss"}
        # The retry facts ride the exception (``FetchError.attempts/profiles``)
        # precisely so this branch can carry them too: the preview states "2
        # attempts" in prose, and a structured payload that omits what its own
        # text says is the contract gap §5.3 exists to close (review round 1,
        # Q1). ``profiles`` is reported only when there was more than one
        # identity to report, matching the fresh-fetch path exactly.
        if error.attempts:
            details["attempts"] = error.attempts
            if error.attempts > 1 and error.profiles:
                details["profiles"] = list(error.profiles)
        if error.failure is not None:
            details["failure_kind"] = error.failure.kind
            if error.failure.vendor:
                details["block_vendor"] = error.failure.vendor
            if error.failure.reference:
                details["block_reference"] = error.failure.reference
            if error.failure.retry_after_s is not None:
                details["retry_after_s"] = error.failure.retry_after_s
            if error.failure.kind in ("blocked", "stall"):
                details["suggested_tool"] = "browser"
        return str(error), details, True
    except Exception as error:  # pragma: no cover - defensive; unexpected transport bug
        return f"web_fetch failed for {normalized!r}: {error}", {"url": normalized}, True

    # ``ok``/``http_error`` are the explicit success booleans the card and any
    # downstream logic branch on without re-parsing the status int (F1). ``ok`` is
    # the friendly form; ``http_error`` is its negation, both carried so a reader
    # can use whichever reads better at the call site.
    http_ok = 200 <= result.status < 300
    result_like: dict[str, Any] = {
        "url": result.url,
        "final_url": result.final_url,
        "status": result.status,
        "content_type": result.content_type,
        "render_method": result.render_method,
        "bytes": result.bytes,
        "complete": result.complete,
        "low_quality": result.low_quality,
        "cache": "miss",
        "ok": http_ok,
        "http_error": not http_ok,
    }
    # Retry/block diagnostics: ADDITIVE keys only. Nothing above changes name,
    # type or meaning, so the TUI card, the UI row model and any stored
    # transcript keep working untouched — and a key is omitted rather than set
    # to None when it has nothing to say, so a reader can test presence.
    result_like["attempts"] = result.attempts
    if result.attempts > 1:
        result_like["profiles"] = list(result.profiles)
    if result.failure_kind:
        result_like["failure_kind"] = result.failure_kind
    if result.block_vendor:
        result_like["block_vendor"] = result.block_vendor
    if result.block_reference:
        result_like["block_reference"] = result.block_reference
    if result.profile != "default":
        result_like["profile"] = result.profile
    if result.retry_after_s is not None:
        result_like["retry_after_s"] = result.retry_after_s
    if result.failure_kind == "blocked":
        # The escalation the agent should take next, as DATA as well as prose —
        # `browser` is write-tier and approval-gated, so this names the step
        # rather than taking it (design §8.1).
        result_like["suggested_tool"] = "browser"

    preview, details, handle = _shape_from_content(
        result_like,
        result.content,
        tool_name,
        context,
        variant=base_variant,
        query=query,
        photo=photo,
    )

    # Record the cache entry pointing at the spill handle (metadata only). Only
    # 2xx responses are cached (M4): a 4xx/5xx cached for the full TTL would
    # replay a transient outage for 15 minutes with no retry, poisoning the URL —
    # a non-2xx result still returns to the caller (with its status leading the
    # preview) but is never stored, so the next request re-hits the network. A
    # binary notice is not worth caching (re-fetching a HEAD-sized notice is
    # cheap and the bytes were never stored), and a store write that failed
    # leaves ``handle`` None — skip caching rather than store a pointer to
    # nothing, which is exactly the dead-handle case test 9 guards against.
    cacheable = photo is None and http_ok and result.render_method != "binary"
    if handle and settings.cache_ttl_seconds > 0 and cacheable:
        write_cache_entry(
            CacheEntry(
                url=normalized,
                final_url=result.final_url,
                spill_handle=str(handle),
                fetched_at_ms=_now_ms(),
                status=result.status,
                content_type=result.content_type,
                render_method=result.render_method,
                complete=result.complete,
                low_quality=result.low_quality,
            ),
            variant,
        )
    # F1: a non-2xx fetch returns as an ERROR result so it is structurally
    # distinct from a successful one — the model sees is_error and the card
    # renders the error treatment, closing the "block page read as content" gap
    # M4 only addressed for caching. The body still rides along (it can carry a
    # useful message) but is never presented as the requested page.
    return preview, details, not http_ok


async def execute_web_fetch(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Execute one fetch, respecting abort and the cache/spill layer."""
    try:
        params = WebFetchParams.model_validate(args)
    except ValidationError as error:
        # Shared with the builtins rather than hand-built here: the fault
        # classification must not depend on WHICH tool the model picked, or
        # `validity` acquires a hidden dependence on tool identity. Same
        # rejection, same class, same "invalid arguments:" voice.
        return validation_error_result(tool_call_id, "web_fetch", error)

    photo = None
    if params.photo:
        from local_operator.web_fetch.photos import PhotoRequest

        photo = PhotoRequest(params.photo)
    preview, details, is_error = await run_fetch(
        params.url,
        photo=photo,
        tool_name="web_fetch",
        raw=params.raw,
        max_bytes=params.max_bytes,
        timeout_seconds=params.timeout_seconds,
        refresh=params.refresh,
        context=context,
        signal=signal,
        query=params.query,
    )
    image = photo.image if photo and not (signal and signal.aborted) else None
    if image is not None and is_error and "status" not in details:
        # Transport failure: no HTTP response, so no preview header above.
        preview = f"{_PHOTO_READY} {preview}"
    result = _result(tool_call_id, "web_fetch", preview, error=is_error, details=details)
    if image is not None:
        result._source_photo = (params.url.strip(), image)
    return result


def build_web_fetch_tool(context: ToolContext | None = None) -> AgentTool | None:
    """Create the tool unless the startup configuration disables web fetch."""
    raw_settings = context.web_fetch_settings if context is not None else None
    if not coerce_fetch_settings(raw_settings).enabled:
        return None
    return AgentTool(
        name="web_fetch",
        label="Web Fetch",
        description=_DESCRIPTION,
        parameters=WebFetchParams.model_json_schema(),
        # Reads a remote resource. Text uses bounded spill/cache; opt-in
        # photos (including uncited candidates) use the durable, deduplicated
        # attachment store. SSRF policy is the guardrail (design §3, §15.2).
        approval_tier="read",
        concurrency="shared",
        interruptible=True,
        execute=execute_web_fetch,
    )
