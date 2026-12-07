"""Prompt-cache keep-alive: re-read an always-on session's prefix across idle gaps.

WHY. An always-on session (the chief of staff, a Team Bridge session) idle-exits
90 s after its last turn and is relaunched per message. Its Anthropic prefix is
cached with the 1-hour TTL, so any gap longer than an hour re-writes the whole
prefix at cache-WRITE price on the next message. Measured on the chief-of-staff
session that motivated this (14 days of ``analytics.db``, ~200k context, Opus):
62 gaps over an hour, 38 of which ended in ``cache_read=0``; a cold request cost
a median $1.98 and a warm re-read $0.079. A request that re-reads the prefix
every 55 minutes, at most 4 times per gap, saved a simulated $77.3 per 14 days
(N=1: $52.5, N=3: $74.9, N=5: $77.0 — the saving plateaus at 4). The busiest
day needed 13 pings, which is what the daily cap of 24 sits above.

MECHANISM. One hidden wake row (``kind="cache_keepalive"``) per session, armed
at every main-thread turn end for ``anchor + ttl - LEAD``. The wake supervisor
relaunches a runtime for it exactly as it does for an ``ask_timeout`` row, and
that runtime sends ONE read-only request over the current prefix (the compaction
advisor's shape: same system blocks, tools and history, ``tool_choice="none"``)
and re-arms the row from the ping's own start. Nothing joins the conversation.

This module is PURE: no clock, no session, no I/O. ``Session`` gathers the
inputs and calls :func:`arm_decision` / :func:`fire_decision`; the unit tests
drive the same functions with tables.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Sequence

__all__ = [
    "ANTHROPIC_5M_CACHE_TTL_S",
    "ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S",
    "ANTHROPIC_5M_IN_TURN_KEEPALIVE_MAX_PINGS",
    "ANTHROPIC_5M_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS",
    "DEFAULT_KEEPALIVE_DAILY_MAX",
    "DEFAULT_KEEPALIVE_MAX_CONSECUTIVE",
    "DEFAULT_KEEPALIVE_MODE",
    "GEMINI_IN_TURN_KEEPALIVE_COLD_MIN_CONTEXT_TOKENS",
    "GEMINI_IN_TURN_KEEPALIVE_INTERVAL_S",
    "GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS",
    "GEMINI_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS",
    "IN_TURN_KEEPALIVE_ENV_VAR",
    "IN_TURN_KEEPALIVE_MIN_SLEEP_S",
    "KEEPALIVE_FIRE_CUSTOM_TYPE",
    "KEEPALIVE_KIND",
    "KEEPALIVE_LEAD_S",
    "KEEPALIVE_MAX_TOKENS",
    "KEEPALIVE_PING_INTERVAL_S",
    "KEEPALIVE_PING_TIMEOUT_S",
    "KEEPALIVE_PURPOSE",
    "KEEPALIVE_ROW_PREFIX",
    "KEEPALIVE_TTL_S",
    "KEEPALIVE_TURN_TEXT",
    "KeepaliveDecision",
    "KeepaliveMode",
    "arm_decision",
    "fire_decision",
    "in_turn_keepalive_decision",
    "in_turn_keepalive_schedule",
    "in_turn_keepalive_sleep_s",
    "prefix_digest",
    "row_id",
]

KeepaliveMode = Literal["off", "chief_of_staff", "always_on"]

#: ``chief_of_staff``: only the session ``aida/state.json`` names. The one
#: measured case; ``always_on`` widens it to the Team Bridge session too.
DEFAULT_KEEPALIVE_MODE: KeepaliveMode = "chief_of_staff"

#: Pings per idle gap before the chain stops and the cold start happens anyway.
#: The backtest's saving plateaus here (module docstring); a dead-quiet night
#: costs at most 4 x ~$0.08 before that.
DEFAULT_KEEPALIVE_MAX_CONSECUTIVE = 4

#: Pings per session per trailing 24 h, counted from the analytics ledger. Above
#: the measured busiest day (13 at N=4); a ledger that cannot be read refuses.
DEFAULT_KEEPALIVE_DAILY_MAX = 24

#: The wake kind and the request purpose (one literal, two namespaces): the
#: ledger's ``by_purpose`` reports the spend under this name. The row predicate
#: lives in ``wakes/store.py`` (``is_cache_keepalive_row``) beside the other
#: internal kinds, because that module must stay stdlib-only.
KEEPALIVE_KIND = "cache_keepalive"
KEEPALIVE_PURPOSE = "cache_keepalive"

#: The transcript custom row recording each fire's outcome (``sent``,
#: ``not_sent``, ``failed``, ``cancelled``) with its reason; written by
#: ``Session._record_keepalive_fire``. Never part of the context.
KEEPALIVE_FIRE_CUSTOM_TYPE = "cache_keepalive_fire"

#: Row ids are ``cache-keepalive:<anchor_ms>`` — a FRESH id per write, so the
#: pump retiring the row that just fired can never remove the re-armed one.
KEEPALIVE_ROW_PREFIX = "cache-keepalive:"

#: Only the 1-hour cache is kept warm. On the 5-minute cache a ping every
#: ~4 minutes would cost more than the cold start it prevents.
KEEPALIVE_TTL_S = 3600.0

#: Fire this long before expiry: the supervisor's scan slice (10 s) plus its
#: engage deadline (180 s, ``wakes/supervisor.py``) plus a relaunch's MCP wait
#: (``DECLARED_MCP_READY_TIMEOUT_S`` = 30 s, ``session/declared_mcp_ready.py``)
#: is 220 s, so a ping that starts late still reads before the entry lapses.
KEEPALIVE_LEAD_S = 300.0

#: Spacing of a chain's pings (``ttl - lead``); the economic pass's cold-next
#: estimate extends the expiry by this much per remaining ping.
KEEPALIVE_PING_INTERVAL_S = KEEPALIVE_TTL_S - KEEPALIVE_LEAD_S

#: The appended user turn. Fixed text, so every ping writes the same few tail
#: tokens; the answer is discarded.
KEEPALIVE_TURN_TEXT = "Reply OK."

#: The generation bound. ``max_tokens`` is not part of the cache key, so this
#: only bounds what the ping can spend on output; small but not 1, so adaptive
#: thinking can stop on its own rather than every ping ending on ``length``.
KEEPALIVE_MAX_TOKENS = 64

#: The ping's own bound once its gates passed. The relaunched runtime counts an
#: in-flight fire as work (it would otherwise idle-exit 3 s after the pump and
#: cancel the request), so a hung stream must not hold it resident forever.
#: Measured on the chief-of-staff session (``analytics.db``, 14 days to
#: 2026-12-01, requests reading >100k cached tokens with <=64 output tokens, the
#: ping's shape): n=229, median 2.1 s, p90 3.5 s, max 10.3 s. 60 s is ~6x that
#: max and still inside the lead's 80 s left after the supervisor (190 s) and
#: MCP (30 s) budgets above.
KEEPALIVE_PING_TIMEOUT_S = 60.0

#: Gemini 4+ in-turn tool-wait keep-alive cadence (4 min).
#:
#: Live 48 h ``analytics.db`` telemetry on ``google-vertex/gemini-4-neon`` shows
#: cache eviction climbing steeply past 4-5 min (22 % miss at 3-4 m, 25 % at
#: 4-5 m, 36 % at 5-10 m, 64 % at 10-30 m), and an evicted cache incurs Vertex's
#: 2-touch cold re-admission miss on the next step (~630 k lost cached tokens in
#: one 15-min subagent ``wait()``). Pinging every 240 s sits safely inside the
#: ~5 min RAM cache cliff and matches Antigravity's ``keepalive.go`` cadence.
GEMINI_IN_TURN_KEEPALIVE_INTERVAL_S: float = 240.0

#: Minimum prompt context size to keep warm during a long tool wait when the
#: previous step already read from cache. Below 64 k tokens a cold re-read is
#: cheap enough that periodic pings are not worth the tail spend.
GEMINI_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS: int = 64_000

#: Higher minimum context size when ``cached_tokens <= 0`` (first step of a
#: large turn or just re-admitted): prevents burning pings on small cold turns
#: while still protecting very large contexts (>=128 k) that are about to pay a
#: steep 2-touch penalty if evicted mid-wait.
GEMINI_IN_TURN_KEEPALIVE_COLD_MIN_CONTEXT_TOKENS: int = 128_000

#: Maximum in-turn pings per contiguous tool-wait window (~16 min total).
#: Bounds worst-case ping spend on a stuck or hour-long tool call while covering
#: typical subagent ``wait()`` and CI/build windows.
GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS: int = 4

#: Anthropic 5-minute ephemeral prompt-cache TTL ceiling (seconds). Any session
#: already on a longer TTL (e.g. 1 h = 3600 s) does not expire during a 4-15 min
#: tool wait and is excluded from in-turn keep-alive pings.
ANTHROPIC_5M_CACHE_TTL_S: float = 300.0

#: Anthropic 5m in-turn tool-wait keep-alive cadence (230 s = 70 s safety lead
#: before the 300 s TTL expires). A single read-only keep-alive ping over a
#: 189k-token warm cache costs ~$0.015 versus ~$0.77 for a cold 5m rewrite
#: after a long build/render/subagent wait (~50x ROI).
ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S: float = 230.0

#: Minimum prompt context size to keep warm during a long tool wait on
#: Anthropic 5m caches. Below 40k tokens a cold rewrite is small enough that
#: periodic pings are not worth the tail overhead.
ANTHROPIC_5M_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS: int = 40_000

#: Maximum in-turn pings per contiguous tool-wait window on Anthropic 5m caches
#: (~15.3 min total), bounding worst-case spend on a stuck tool call.
ANTHROPIC_5M_IN_TURN_KEEPALIVE_MAX_PINGS: int = 4

#: Environment kill switch for in-turn prompt-cache keep-alive (falsy values
#: ``0`` / ``false`` / ``no`` / ``off`` disable it).
IN_TURN_KEEPALIVE_ENV_VAR: str = "LOP_IN_TURN_CACHE_KEEPALIVE"

#: Minimum anchored in-turn keep-alive sleep (seconds). Clamps overdue anchors
#: away from zero so a rapid tool loop still yields to the event loop while
#: firing well before the 300 s TTL expires.
IN_TURN_KEEPALIVE_MIN_SLEEP_S: float = 1.0


def _is_anthropic_claude_model_id(model_id: str) -> bool:
    """Whether ``model_id`` names an Anthropic Claude model across providers.

    Pure string check (no ``local_operator.model`` or ``providers`` import) so
    :mod:`local_operator.compaction.keepalive` stays import-isolated while
    covering ``anthropic``, ``bedrock``, ``openrouter``, and ``radient`` slugs.
    """
    return bool(model_id) and "claude" in model_id.casefold()


def in_turn_keepalive_schedule(model_id: str) -> tuple[float, int] | None:
    """Return ``(interval_s, max_pings)`` for a supported in-turn keep-alive model."""
    if _is_gemini_4_or_later_model_id(model_id):
        return (GEMINI_IN_TURN_KEEPALIVE_INTERVAL_S, GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS)
    if _is_anthropic_claude_model_id(model_id):
        return (
            ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S,
            ANTHROPIC_5M_IN_TURN_KEEPALIVE_MAX_PINGS,
        )
    return None


def in_turn_keepalive_sleep_s(
    *,
    now_monotonic: float,
    last_turn_started: float | None,
    interval_s: float = ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S,
) -> float:
    """Compute the anchored sleep duration before the next in-turn keep-alive ping.

    WHY: Anthropic's 5m TTL is refreshed when a request STARTS (not when a tool
    batch begins). Sleeping a fresh ``interval_s`` from tool-batch entry ignores
    streaming latency and earlier sequential tool calls, letting the total
    start-to-start span cross 240-300 s without ever firing a ping. Anchoring
    the deadline to ``last_turn_started`` subtracts the time already elapsed
    since the last turn (or warm keep-alive) started, clamped to
    ``[IN_TURN_KEEPALIVE_MIN_SLEEP_S, interval_s]`` (and never exceeding
    ``interval_s`` when ``interval_s`` is smaller than ``1.0`` in fast tests).
    """
    if not math.isfinite(interval_s) or interval_s <= 0.0:
        return 0.0
    if (
        last_turn_started is None
        or not math.isfinite(now_monotonic)
        or not math.isfinite(last_turn_started)
    ):
        return float(interval_s)
    elapsed = now_monotonic - last_turn_started
    remaining = float(interval_s) - elapsed
    return min(float(interval_s), max(IN_TURN_KEEPALIVE_MIN_SLEEP_S, remaining))


def _is_gemini_4_or_later_model_id(model_id: str) -> bool:
    """Whether ``model_id`` names Gemini 4+, keeping ``model`` off import time.

    Deferred import is load-bearing for ``compaction`` import isolation (matching
    ``compaction/pruning.py``): short-circuiting non-Gemini ids avoids touching
    ``local_operator.model`` on Anthropic/OpenAI/mock paths while delegating
    Gemini version parsing to :func:`local_operator.model.ids.is_gemini_4_or_later`.
    """
    if not model_id or "gemini" not in model_id.casefold():
        return False
    from local_operator.model.ids import is_gemini_4_or_later

    return is_gemini_4_or_later(model_id)


def row_id(anchor_ms: int) -> str:
    return f"{KEEPALIVE_ROW_PREFIX}{int(anchor_ms)}"


def prefix_digest(
    system_blocks: Sequence[str], tools: Iterable[Any], message_ids: Sequence[str]
) -> str:
    """sha256 over what the cached prefix is made of: system, tools, history ids.

    ``message_ids`` is the id of every message in the transcript's replay of
    the context (``""`` for one without an id, so it still counts; see
    ``Session._keepalive_prefix_digest`` for why the replay and not the live
    list), in journal order. The row stores the digest AND
    that count; the fire hashes only its context's FIRST ``count`` ids. A
    message appended since (a quiet peer message, which never runs a turn) is
    therefore not part of the comparison: the ping sends it as uncached tail
    and still reads the prefix. Hashing the arm-time LAST id instead refused
    every such fire, which on the chief of staff (a peer message every ~30
    min) killed every overnight chain before its first ping. A message removed
    or replaced at or before the recorded span (compaction rewrote history)
    shifts an id and still refuses.

    Computed by the SAME call at turn end (stored on the row) and at fire (after
    the relaunched runtime's tools connected). A mismatch means the ping would
    write a new prefix rather than read the old one, so it is not sent. Tools
    are reduced to their wire fields; ``execute`` and other callables never
    reach the provider and are not stable across processes.

    The ids are hashed IN ORDER, so the digest compares the persisted replay at
    arm against the persisted replay at fire: it refuses a row added, removed or
    replaced at or before the recorded span. It is not proof that the ping
    re-sends the bytes the cached request held. A live-vs-journal order
    difference made in an earlier turn of the same runtime sits inside the
    cached span from the next turn on, so the first ping after a relaunch pays
    one cache write for the span after that swap, and the chain ends on
    ``low_read`` when the read falls below half the context — bounded at one
    write per chain. See ``Session._keepalive_prefix_digest``.
    """
    wire_tools = [
        {
            "name": str(getattr(tool, "name", "")),
            "description": str(getattr(tool, "description", "")),
            "parameters": getattr(tool, "parameters", {}) or {},
        }
        for tool in tools
    ]
    payload = json.dumps(
        {
            "system": list(system_blocks),
            "tools": wire_tools,
            # A key the pre-split digest never used, so a row armed by that
            # build can never compare equal here: it refuses once and clears.
            "message_ids": list(message_ids),
        },
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class KeepaliveDecision:
    """``ok`` plus the reason, logged at INFO either way (the runtime log is INFO-only)."""

    ok: bool
    reason: str


def arm_decision(
    *,
    mode: str,
    covered: bool,
    is_subagent: bool,
    ttl_s: float | None,
    anchor_ms: int,
    cache_read_tokens: int,
    cache_write_1h_tokens: int,
    route_matches: bool,
    other_wake_due_ms: int | None,
    remaining_pings: int,
    saver_active: bool,
) -> KeepaliveDecision:
    """Whether a turn end (or a ping) should arm the next keep-alive row.

    ``remaining_pings`` is ``keepalive_max_consecutive`` minus the pings this
    chain already sent: a turn end passes the whole budget, a ping passes what
    is left after it, so a spent chain writes no row it would only refuse.

    ``covered`` is the identity half of ``mode`` (the session is the chief of
    staff, or the Team Bridge session under ``always_on``), resolved by the
    caller because it needs config reads.

    The cache-activity rule is deliberately NOT "skip when nothing was read": a
    cold request (read 0, the whole prefix written at 1h) is exactly the one
    worth keeping warm. Only a request that neither read nor wrote a 1h entry
    has nothing to keep.

    ``saver_active``: Radient Saver reduces (or may reduce) this session's
    turns. The splice rewrites a turn's leading messages into epochs, and the
    ping, not being a turn, is never spliced, so it would pay a full write of
    a prefix the next turn does not send. Routing the ping through the splice
    instead was rejected: a splice can upload, bill and re-cut epochs, which a
    request that must be a pure re-read cannot risk.
    """
    if mode == "off":
        return KeepaliveDecision(False, "mode_off")
    if is_subagent:
        return KeepaliveDecision(False, "subagent")
    if not covered:
        return KeepaliveDecision(False, "not_covered")
    if saver_active:
        return KeepaliveDecision(False, "saver_active")
    if remaining_pings <= 0:
        return KeepaliveDecision(False, "consecutive_cap")
    if ttl_s != KEEPALIVE_TTL_S:
        return KeepaliveDecision(False, "not_1h_cache")
    if anchor_ms <= 0:
        return KeepaliveDecision(False, "no_cache_anchor")
    if cache_read_tokens <= 0 and cache_write_1h_tokens <= 0:
        return KeepaliveDecision(False, "no_cache_activity")
    if not route_matches:
        return KeepaliveDecision(False, "route_mismatch")
    expiry = int(anchor_ms + KEEPALIVE_TTL_S * 1000)
    if other_wake_due_ms is not None and other_wake_due_ms < expiry:
        # That fire's own request re-reads the prefix in time.
        return KeepaliveDecision(False, "wake_keeps_cache_warm")
    return KeepaliveDecision(True, "armed")


def fire_decision(
    *,
    now_ms: int,
    anchor_ms: int,
    attempt: int,
    max_consecutive: int,
    daily_count: int | None,
    daily_max: int,
    stored_digest: str,
    current_digest: str | None,
    route_matches: bool,
    busy: bool,
    saver_active: bool,
) -> KeepaliveDecision:
    """Whether a fired keep-alive row may send its ping now.

    Ordered cheapest first; every refusal retires the chain (the next real turn
    end arms a fresh one).
    """
    if now_ms >= int(anchor_ms + KEEPALIVE_TTL_S * 1000):
        # A late fire (the Mac slept through the due time): the entry is gone
        # and a ping would only pay the cold write the next message pays anyway.
        return KeepaliveDecision(False, "expired")
    if attempt >= max_consecutive:
        return KeepaliveDecision(False, "consecutive_cap")
    if saver_active:
        # Checked again at fire: Saver can be switched on between the arm and
        # a relaunched runtime's fire, and the digest does not see the splice.
        return KeepaliveDecision(False, "saver_active")
    if busy:
        # A turn, compaction or advisor owns the conversation; its own end
        # re-arms with a fresher anchor.
        return KeepaliveDecision(False, "busy")
    if not route_matches:
        return KeepaliveDecision(False, "route_mismatch")
    if daily_count is None:
        return KeepaliveDecision(False, "ledger_unreadable")
    if daily_count >= daily_max:
        return KeepaliveDecision(False, "daily_cap")
    if not stored_digest or current_digest != stored_digest:
        return KeepaliveDecision(False, "prefix_changed")
    return KeepaliveDecision(True, "ping")


def in_turn_keepalive_decision(
    *,
    model_id: str,
    context_tokens: int,
    cached_tokens: int,
    saver_active: bool,
    env_disabled: bool = False,
    mode: str = DEFAULT_KEEPALIVE_MODE,
    cache_ttl_s: float | None = None,
) -> KeepaliveDecision:
    """Whether a live tool batch should run bounded in-turn keep-alive pings.

    Unlike idle-gap :func:`arm_decision` (which is scoped to always-on
    Anthropic 1 h sessions), in-turn keep-alive protects active sessions — main
    and subagents — while blocked inside a long tool call on:

    - **Gemini 4+** (Vertex AI, AI Studio, OpenRouter, Radient, Google OAuth):
      ``>= 64k`` warm or ``>= 128k`` cold context, 240 s cadence.
    - **Anthropic Claude 5-minute prompt caches** (Anthropic, Bedrock,
      OpenRouter, Radient): only when ``cache_ttl_s is None or cache_ttl_s <=
      300.0`` (1 h caches return ``long_ttl``), ``context_tokens >= 40_000``,
      and ``cached_tokens > 0`` (must already have a warm cache entry — never
      fire a cold write as a keep-alive ping), 230 s cadence.

    Setting ``mode="off"`` or setting :data:`IN_TURN_KEEPALIVE_ENV_VAR` to a
    falsy value opts out explicitly.
    """
    if env_disabled:
        return KeepaliveDecision(False, "env_disabled")
    if mode == "off":
        return KeepaliveDecision(False, "mode_off")
    if saver_active:
        return KeepaliveDecision(False, "saver_active")
    if _is_gemini_4_or_later_model_id(model_id):
        if context_tokens < GEMINI_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS:
            return KeepaliveDecision(False, "below_min_context")
        if cached_tokens <= 0 and context_tokens < GEMINI_IN_TURN_KEEPALIVE_COLD_MIN_CONTEXT_TOKENS:
            return KeepaliveDecision(False, "not_warm")
        return KeepaliveDecision(True, "ok")
    if _is_anthropic_claude_model_id(model_id):
        if cache_ttl_s is not None and cache_ttl_s > ANTHROPIC_5M_CACHE_TTL_S:
            return KeepaliveDecision(False, "long_ttl")
        if context_tokens < ANTHROPIC_5M_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS:
            return KeepaliveDecision(False, "below_min_context")
        if cached_tokens <= 0:
            return KeepaliveDecision(False, "not_warm")
        return KeepaliveDecision(True, "ok")
    return KeepaliveDecision(False, "unsupported_model")
