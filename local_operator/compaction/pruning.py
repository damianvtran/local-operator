"""Cache-aware pruning of tool outputs.

In-place blanking, never deletion: provider conversations must keep every
tool-call/tool-result pair intact or the next request is rejected, so pruning
replaces a victim's content with a short notice and marks it ``pruned`` in its
details. The flags never reach provider wire formats.

Two passes (``pruneSupersededToolResults``):

(a) **Superseded results** — a later tool result for the same path, or with
    the same explicitly declared ``details['supersede_key']``, makes the
    earlier output dead weight. Results with neither key are exempt: grouping
    pathless results by tool name would collapse legitimately distinct output.
(b) **Useless-flagged results** — tools self-flag contextually worthless
    output (zero-match search, timed-out wait); blanked once consumed.

Prompt-cache guards (the whole point of doing this carefully):

- Sent-prefix guard: a candidate the provider has already been SENT (it sits
  before the newest assistant message — see :func:`_sent_prefix_end`) is left
  alone while the cache may still hold it, and waits for the idle flush or for
  compaction (which rebuilds the cache anyway). The only exception is a
  superseded victim at least as large as the suffix it invalidates (see
  :data:`OVERSIZED_SUPERSEDE_TOKENS`). The useless pass has no such exception:
  a worthless-once-consumed result does not repay a warm re-write on any
  horizon the supersede arithmetic promises. Candidates in the not-yet-sent
  tail (the tool batch that just landed) are blanked freely: no cache entry
  covers them, so the rewrite costs nothing.

  WHY structural, not a token budget. The guard used to let through any
  candidate whose SUFFIX was under ``cache_warm_suffix_tokens`` (8,000
  estimated tokens), on the theory that re-writing 8k tokens is cheap. The
  provider does not re-write "the suffix", though. It reads the longest
  prefix ending at a block it previously MARKED, found by walking back at
  most ~20 content blocks from the new request's markers. Mutating a block
  the previous request covered invalidates every entry written since. In a
  frame-dense run the next valid entry is usually out of lookback reach, so
  the read collapses to the system head and the whole conversation is
  re-written. Measured on this fleet (7d, analytics ``calls`` table plus
  transcript replays through ``AnthropicClient._build_body``): subagent
  prefix breaks were 54% of all Anthropic cache writes. In the replayed
  sessions, the first divergent byte of a break was a blank written by this
  sweep before the previous request's final marker. Session 0d598f9ee38e
  read exactly the 27,967-token system head and re-wrote 165-168k tokens on
  7 consecutive calls, 5-8 s apart, each right after a stale-frame blank of
  a frame with only ~2.4k estimated tokens after it. Carrying a stale frame
  instead costs its tokens at the cache-READ rate (0.1x), and one avoided
  break pays for that over hundreds of calls.
- Idle flush: once ``now - last_activity >= idle_flush_ms`` the provider cache
  is provably cold (the default 90 min exceeds Anthropic's 1 h long-retention
  TTL), so re-writing the sent region is free and every candidate flushes in
  one batch. The session stamps ``last_activity`` at every completed
  provider call and hands each sweep the stamp of the call that just
  completed, so a post-call sweep measures the gap before the NEXT request
  (a 90-minute tool flushes). The user's wait between runs is judged once,
  at run START before the first request, against that same stamp; a fresh
  process seeds it from the transcript's newest usage, so a session resumed
  hours later is seen as idle too (agent review round 2, R2-M1). A
  run-end-only stamp read 0 for the whole of a subagent's first run, which
  made every boundary look idle.
- Batch flush: the sent-prefix guard keeps stale content resident while warm,
  so something has to bound it short of compaction. When the retained stale
  set crosses a ceiling (:func:`stale_flush_due`), every candidate flushes at
  once: one prefix break per batch instead of one per frame. Without it a
  screenshot loop climbed to 58 resident frames and was summarized mid-task
  by the 16 MB wire trigger, and on a 200k-window model it crossed
  Anthropic's 100-images-per-request 400 (review M1, QA Q3). The stale set
  is stale frames AND superseded reads, so a text-only session that re-reads
  files is bounded too (review round 2), and the session evaluates it at
  every tool boundary, not only where a compaction pass might run (QA Q5).
- ``MIN_PRUNE_TOKENS`` floor: blanking a result smaller than the floor costs
  more than it saves (the placeholder itself has a token cost) and only churns
  the cache — skip it.
- Never blank ``is_error`` results (errors are signal), and never blank skill
  or guide reads (``skill://``/``guide://`` paths or the ``skill`` tool) — a
  pruned skill or guide forces the model into a re-read loop.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import re
import struct
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

from local_operator.harness.replay_bound import MEMORY_RECOVERY_KEY
from local_operator.harness.types import (
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    CapturedFrame,
    Content,
    ImageContent,
    Message,
    TextContent,
    ToolCall,
)

from .marker import marker_exists
from .tokens import (
    IMAGE_TOKEN_ESTIMATE,
    estimate_tokens,
    estimate_wire_bytes,
    invalidate_message_cache,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GEMINI_4_DURABLE_IDLE_FLUSH_MS",
    "GEMINI_4_STALE_FLUSH_MAX_FRAMES",
    "GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES",
    "GEMINI_4_VERTEX_DURABLE_IDLE_FLUSH_MS",
    "IDLE_FLUSH_MS",
    "INVALID_ARGUMENTS_NOTICE",
    "CaptureElision",
    "CapturePartition",
    "MIN_PRUNE_TOKENS",
    "OPENAI_IMAGE_TOKEN_ESTIMATE",
    "PIGGYBACK_STALE_ACTION_ARGS_MIN_CHARS",
    "PIGGYBACK_STALE_ACTION_ARGS_MIN_SAVED_CHARS",
    "PIGGYBACK_STALE_ARGS_KEEP_RECENT_TURNS",
    "PIGGYBACK_STALE_EVAL_CODE_HEAD_CHARS",
    "PIGGYBACK_STALE_EVAL_CODE_MIN_CHARS",
    "PIGGYBACK_STALE_EVAL_CODE_MIN_SAVED_CHARS",
    "PIGGYBACK_STALE_EVAL_CODE_TAIL_CHARS",
    "PIGGYBACK_STALE_TEXT_DEEP_KEEP_RECENT_TURNS",
    "PIGGYBACK_STALE_TEXT_DEEP_MIN_CHARS",
    "PIGGYBACK_STALE_TEXT_DEEP_MIN_SAVED_CHARS",
    "PIGGYBACK_STALE_TEXT_DEEP_STUB_EDGE_CHARS",
    "PIGGYBACK_STALE_TEXT_KEEP_RECENT_TURNS",
    "PIGGYBACK_STALE_TEXT_MIN_CHARS",
    "PIGGYBACK_STALE_TEXT_MIN_SAVED_CHARS",
    "PIGGYBACK_STALE_TEXT_STUB_EDGE_CHARS",
    "PROVIDER_IMAGE_LIMIT_OPENAI",
    "SESSION_KEEP_RECENT_FRAMES",
    "STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS",
    "STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES",
    "STALE_FLUSH_ECONOMIC_MAX_BREAKEVEN_TURNS",
    "STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS",
    "STALE_FLUSH_ECONOMIC_MIN_FRAMES",
    "STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS",
    "STALE_FLUSH_HIGH_CONTEXT_MAX_BREAKEVEN_TURNS",
    "STALE_FLUSH_HIGH_CONTEXT_MAX_REWRITE_TOKENS",
    "STALE_FLUSH_HIGH_CONTEXT_MIN_FRAMES",
    "STALE_FLUSH_HIGH_CONTEXT_MIN_FREED_TOKENS",
    "STALE_FLUSH_HIGH_CONTEXT_MIN_TOKENS",
    "STALE_FLUSH_HIGH_CONTEXT_TOKEN_MIN_FRAMES",
    "STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES",
    "STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES",
    "STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES",
    "STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE",
    "STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES",
    "STALE_FLUSH_HIGH_DISCOUNT_MAX_REQUEST_IMAGES",
    "STALE_FLUSH_HIGH_DISCOUNT_MIN_WINDOW",
    "STALE_FLUSH_HIGH_DISCOUNT_RATIO",
    "STALE_FLUSH_MAX_FRAMES",
    "STALE_FLUSH_MAX_REQUEST_IMAGES",
    "STALE_FLUSH_MAX_TEXT_BYTES",
    "STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN",
    "STALE_FLUSH_WIRE_TRIGGER_SHARE",
    "STALE_FRAME_NOTICE",
    "STALE_TOOL_READ_IMAGES_KEEP",
    "STALE_TOOL_READ_IMAGES_TRIGGER",
    "SUPERSEDED_NOTICE",
    "USELESS_NOTICE",
    "apply_capture_elisions",
    "compute_suffix_tokens",
    "count_frame_messages",
    "count_stale_observations",
    "downscale_stale_frames",
    "fit_frames_to_wire_budget",
    "idle_flush_ms_for_model",
    "partition_captures",
    "provider_image_limit",
    "prune_stale_frames",
    "prune_stale_frames_in_place",
    "prune_tool_outputs",
    "reclaim_captures_to_wire_budget",
    "shed_frames_to_wire_budget",
    "shed_stale_frames",
    "StaleSet",
    "stale_flush_ceilings_for_model",
    "stale_flush_ceilings_for_route",
    "stale_flush_due",
    "stale_flush_reason",
    "stale_flush_wire_trigger_share_for_route",
    "stale_set",
]

#: Generic pruning floor. Below this, blanking recovers nothing — the
#: placeholder costs tokens too — so a sub-floor prune only grows the context
#: and churns the prompt cache.
MIN_PRUNE_TOKENS = 50

#: Exact placeholder written over a superseded tool result.
SUPERSEDED_NOTICE = "[Superseded by a newer result for the same resource]"

#: Exact placeholder written over an elided useless tool result.
USELESS_NOTICE = "[Uneventful result elided]"

#: Exact placeholder written over an ``invalid_arguments`` error result that the
#: model immediately retried and succeeded on for the same tool.
INVALID_ARGUMENTS_NOTICE = "[Pruned invalid-arguments error — resolved on retry]"

#: Exact placeholder written over a screenshot that a newer view of the same
#: surface has superseded (see :func:`prune_stale_frames`).
STALE_FRAME_NOTICE = "[screenshot omitted]"

#: Minimum size for the Fix C oversized-supersede exception (see
#: :func:`prune_tool_outputs`). The sent-prefix guard exists because blanking
#: forces the provider to re-write everything after the victim at the
#: cacheWrite premium, so a small victim costs more than it saves. That
#: arithmetic inverts only when the victim itself outweighs the suffix it
#: invalidates: the suffix is re-written once, while the victim would be
#: re-billed on every request until compaction, so a victim at least as
#: large as its suffix is repaid on the NEXT request alone. The exception
#: therefore compares the victim estimate against the ACTUAL suffix
#: (``suffix_tokens[i]``), never against a fixed number alone. This constant
#: is only a floor beneath that comparison (8,000 estimated tokens), so the
#: exception never fires for a small victim. It deliberately does NOT apply to the useless
#: pass (see the module docstring). This is NOT an earlier trigger: pruning
#: already runs post-turn (session._maybe_compact -> _plan_compaction);
#: the victims that accumulated did so because this guard deferred them,
#: so the guard is where the fix belongs.
OVERSIZED_SUPERSEDE_TOKENS = 8000

#: Minimum superseded victim size before breaking a warm sent prefix mid-turn
#: on high-discount prompt-cache routes (``cache_read_to_write_ratio <= 0.10``,
#: i.e. >=10x-25x write-to-read pricing such as Sonnet 5.5 / GPT-6.2 Sol).
#: On a 25x write-to-read route, rewriting ``suffix_tokens`` costs 25x per
#: token while keeping the victim costs 1x/turn; requiring
#: ``max(64_000, int(suffix_tokens[i] * 0.5 / ratio))`` avoids mid-turn full
#: prefix wipes that cannot repay their cache-write penalty.
OVERSIZED_SUPERSEDE_HIGH_DISCOUNT_MIN_TOKENS = 64_000

#: How many of the newest frame-bearing messages the session-side stale-frame
#: sweep always keeps (see :func:`prune_stale_frames_in_place`). Two, not one:
#: a before/after capture pair — the flow the sweep must not break — is exactly
#: "the newest two frames" while the comparison is in flight, and a newest-2
#: window still leaves the measured majority droppable on this fleet (83.9%
#: of resident frames sat outside it, 91.7% outside newest-1). The evaluation
#: runner keeps more (3) because a screen-driving loop re-frames every step.
SESSION_KEEP_RECENT_FRAMES = 2

#: Idle flush window. 90 minutes exceeds Anthropic's 1 h long-retention TTL,
#: so a gap this long proves the prompt cache cold and a blank costs nothing.
#: The session's pre-run sweep reads it too, so the two cannot disagree.
IDLE_FLUSH_MS = 5_400_000

#: Idle flush window for Gemini 4+ on Gemini API / AI Studio and general
#: Gemini 4 routes (OpenRouter, Radient, future Google OAuth): 12 hours matches
#: Google's Dec 4, 2026 durable SSD implicit caching rollout on AI Studio so a
#: multi-hour gap does not flush a still-warm prefix.
GEMINI_4_DURABLE_IDLE_FLUSH_MS = 12 * 3_600_000

#: Idle flush window for Gemini 4+ on Vertex AI: 24 hours matches Vertex AI's
#: documented 24 h durable SSD implicit caching window.
GEMINI_4_VERTEX_DURABLE_IDLE_FLUSH_MS = 24 * 3_600_000

#: Batch-flush ceilings (see :func:`stale_flush_due`). The sent-prefix guard
#: keeps stale frames and superseded reads resident while the cache is warm;
#: these decide when carrying them costs more than the ONE prefix break that
#: flushing them all at once costs. Whichever ceiling is hit first wins.
#:
#: Measured (PR #3004, review and QA round 1): with the old per-frame sweep a
#: screenshot loop peaked at 2 resident frames; with the guard and no ceiling
#: it peaked at 58 (live probe, 80 reads of ~220 KB: 15.3 MB, then two
#: summary compactions mid-task) and, on the replayed 0d598f9ee38e, at 338
#: images per request.
#:
#: Stale-frame count. On 90-95% prompt-cache discounts (12.5x-25x write-to-read
#: cost ratio), carrying 8 stale frames costs <$0.001/turn in cache reads while
#: a single full-prefix break rewrites the entire conversation at the write
#: rate ($0.04-$0.06, requiring 50+ turns to break even). Raising the frame
#: ceiling to 24 eliminates mid-task full-prefix invalidations in typical
#: 20-30 turn visual sessions while keeping ``STALE_FLUSH_MAX_REQUEST_IMAGES``
#: (50), ``PROVIDER_IMAGE_LIMIT_SMALL_WINDOW`` (100 - margin 10), and
#: ``STALE_FLUSH_WIRE_TRIGGER_SHARE`` (0.65) as hard guardrails.
STALE_FLUSH_MAX_FRAMES = 24

#: Absolute cap on images in one request, below every provider's limit. The
#: per-model limit below is lower for small-window models.
STALE_FLUSH_MAX_REQUEST_IMAGES = 50

#: Anthropic's per-request image limit by context window: 100 images on
#: 200k-window models, 600 on larger ones. Measured live (QA round 1, C2c):
#: 101 images on claude-haiku-4-5 returned ``HTTP 400 Too much media: 0
#: document pages + 101 images > 100``. An unknown window is treated as the
#: small one, the safe direction.
PROVIDER_IMAGE_LIMIT_SMALL_WINDOW = 100
PROVIDER_IMAGE_LIMIT_LARGE_WINDOW = 600
PROVIDER_IMAGE_LIMIT_LARGE_WINDOW_MIN = 1_000_000

#: OpenAI's documented per-request image limit (500 images per request) on
#: large-window OpenAI models (e.g. ``gpt-6.2-sol``'s 872k/1.05M context).
PROVIDER_IMAGE_LIMIT_OPENAI = 500

#: Minimum context window for OpenAI routes to qualify for the large-window
#: high-discount tier and :data:`PROVIDER_IMAGE_LIMIT_OPENAI`. Covers modern
#: >=400k OpenAI models (including ``gpt-6.2-sol``'s 872k effective window)
#: while keeping small-window or unknown routes on the conservative 100-image
#: cap.
STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN = 400_000

#: Headroom under the provider's image limit: the request about to be sent
#: adds the frames of the batch that just landed (a parallel read batch can
#: add several), so flushing exactly AT the limit would still 400.
PROVIDER_IMAGE_LIMIT_MARGIN = 10

#: Stale bytes as a share of the wire-byte compaction trigger. At 65%
#: (10.4 MB of the default 16 MB wire trigger) the flush still lands with
#: 5.6 MB of headroom before wire-byte compaction summarizes the session,
#: while preventing premature every-few-screenshots prefix cache wipes when
#: large transparent or non-JPEG frames are carried (at the previous 25% /
#: 4 MB share, four ~1 MB screenshots triggered a full-prefix invalidation
#: before :data:`STALE_FLUSH_MAX_FRAMES` was even reached).
STALE_FLUSH_WIRE_TRIGGER_SHARE = 0.65

#: Stale-byte share of the wire-byte compaction trigger on verified >=10x
#: cache-discount large-window routes (``context_window >= 1_000_000``, or
#: OpenAI direct/aggregator ``openai/*`` with ``context_window >= 400_000``).
#: Pairs with the 20 MB non-OpenAI trigger (17.0 MB stale ceiling, 15 MB under
#: Anthropic's 32 MB cap) and the 28 MB OpenAI trigger (23.8 MB stale ceiling,
#: 26 MB under OpenAI's 50 MB cap) so high-discount visual sessions do not wipe
#: their prompt cache every ~35 frames while ``max_frames = 180`` sits unreachable.
STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE = 0.85

#: Stale TEXT bytes (superseded reads) that force a flush. Text has no image
#: limit and rarely approaches the wire trigger, so without its own ceiling a
#: session that re-reads files would carry every old copy until compaction
#: (agent review round 2: the ceiling was consulted only for browser
#: sessions). 128 KB is ~32k tokens: re-read at the 0.1x cache-read rate it
#: costs ~3.2k token-equivalents per call, while one flush of a ~150k context
#: costs ~190k at the 1.25x write rate, so the carry repays the avoided break
#: for ~60 calls. The measured break-heavy subagents ran 100-370 calls, and
#: the ceiling also caps the dead weight at ~16% of a 200k window.
STALE_FLUSH_MAX_TEXT_BYTES = 128_000

#: Gemini 4+ stale-frame batch-flush ceiling (currently equal to
#: :data:`STALE_FLUSH_MAX_FRAMES`, kept separate so Gemini 4+ retains its own
#: independent knob if the default ceiling changes). Hard caps
#: (:data:`STALE_FLUSH_MAX_REQUEST_IMAGES`, :func:`provider_image_limit`, and
#: :data:`STALE_FLUSH_WIRE_TRIGGER_SHARE`) stay unchanged.
GEMINI_4_STALE_FLUSH_MAX_FRAMES = 24

#: Gemini 4+ stale text-byte batch-flush ceiling (~128k tokens ≈ 12.2% of a 1M
#: context window). Matches Anthropic's carry-vs-rewrite break-even at
#: Gemini 4's 0.05x (95% discount) cache-read rate and 1M context window.
GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES = 512_000

#: Maximum verified ``cache_read / cache_write`` rate ratio (>=10x write-to-read
#: discount) that qualifies a serving route for extended stale-frame ceilings.
#: Covers Anthropic Opus/Sonnet 5.x (0.04-0.08), OpenAI GPT-6.x (0.04-0.10),
#: Gemini 4.x (0.05), and DeepSeek V4.x (0.02-0.10).
STALE_FLUSH_HIGH_DISCOUNT_RATIO = 0.10

#: Ultra-high-discount cache ratio threshold (>=20:1 write-to-read ratio,
#: e.g. 0.04 on 25:1 Bedrock/OpenAI routes and 0.05 on 20:1 Gemini routes)
#: where optional late-run economic flushes need more wall headroom to pay back.
STALE_FLUSH_ULTRA_HIGH_DISCOUNT_RATIO = 0.05

#: Default remaining wall-clock floor (seconds) below which optional economic
#: stale flushes are suppressed on capped runs.
STALE_FLUSH_LATE_SUPPRESS_WALL_S = 240.0

#: Extended remaining wall-clock floor (seconds) on verified >=20:1 caches.
STALE_FLUSH_ULTRA_HIGH_DISCOUNT_LATE_SUPPRESS_WALL_S = 360.0

# Tight IEEE-754 double-precision tolerance at the exact 0.10 boundary so
# exact-10x float divisions (e.g. 0.10000000000000002) qualify while any real
# >10% ratio (e.g. 0.1001) stays strictly rejected.
_STALE_FLUSH_RATIO_EPSILON = 1e-9

#: Minimum context window required before raising stale-frame ceilings on
#: high-discount prompt-cache routes. Smaller or unknown windows retain the
#: conservative legacy ceilings.
STALE_FLUSH_HIGH_DISCOUNT_MIN_WINDOW = 200_000

#: Extended stale-frame batch-flush ceiling on verified >=10x cache-discount
#: routes with a >=200k context window. On 90-96% prompt-cache discounts,
#: carrying superseded screenshots at the cache-read rate is ~10-25x cheaper
#: than invalidating the entire cached conversation prefix mid-task; 80 frames
#: covers long visual episodes without premature prefix breaks while remaining
#: strictly under the 90-image safe provider cap.
STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES = 80

#: Extended per-request image cap on verified >=10x cache-discount routes.
#: Strictly under Anthropic's 100-image 200k limit (with 10-image batch
#: headroom) and 600-image 1M limit.
STALE_FLUSH_HIGH_DISCOUNT_MAX_REQUEST_IMAGES = 90

#: Large-window stale-frame batch-flush ceiling on verified >=10x
#: cache-discount routes with >=1M context (Anthropic/Gemini/etc., 600-image
#: provider cap) or >=400k OpenAI context (500-image provider cap). Tightened
#: to 110 so long visual runs flush stale frames before carrying excessive
#: image bloat while staying well below provider caps.
STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES = 110

#: Large-window per-request image cap on verified >=10x cache-discount routes.
#: Preserves 15-image batch headroom above :data:`STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES`.
STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES = 125

#: Large-window stale text-byte batch-flush ceiling (~128k tokens) on verified
#: >=10x cache-discount large-window routes. Carrying 128 KB (~32k cached
#: tokens) costs ~$0.003/turn at 0.04-0.10x cache-read pricing versus ~$0.25+
#: for a full-prefix rewrite on large contexts.
STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES = 512_000

#: Calibrated per-image fallback token estimate for OpenAI routes (direct OpenAI
#: or aggregator ``openai/*``) when image headers cannot be sniffed. Calibrated
#: to measured 1280x720 OpenAI vision billing (~1,140 tok/img, aligned with the
#: header-sniffed ``1.2 * patches = 1,104`` formula in
#: :func:`_block_image_token_estimate`) so fallback accounting does not undercount
#: vision tokens by ~34% relative to provider billing.
OPENAI_IMAGE_TOKEN_ESTIMATE = 1140

#: Minimum stale image count before the economic breakeven flush check
#: evaluates whether blanking stale images repays rewriting the uncached
#: conversation history on default / <=200k-window or non-high-discount routes.
STALE_FLUSH_ECONOMIC_MIN_FRAMES = 80

#: Minimum stale image count before the economic breakeven flush check fires on
#: verified high-discount large-window routes (``context_window >= 400_000`` and
#: ``cache_read_to_write_ratio <= 0.10``). Tuned to 50 together with
#: :data:`STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS` (35,000) and
#: :data:`STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS` (14.0) so long
#: visual runs flush stale frames mid-episode before carrying 120 frames or
#: crossing 2x long-context pricing cliffs.
STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES = 50

#: Minimum estimated image tokens freed (``stale_images * per_image_tokens``)
#: before an economic stale-image flush may fire. Aligned with 50 stale frames
#: on both OpenAI (~750 tok/img -> 37,500 tok) and Anthropic (~1,200 tok/img ->
#: 60,000 tok).
STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS = 35_000

#: Maximum payback horizon (in turns) for an economic stale-image flush on
#: default routes: ``(surviving_rewrite_tokens / cache_read_to_write_ratio) /
#: freed_image_tokens``.
STALE_FLUSH_ECONOMIC_MAX_BREAKEVEN_TURNS = 8.0

#: Payback horizon (in turns) on verified high-discount large-window routes
#: (``context_window >= 400_000`` and ``cache_read_to_write_ratio <= 0.10``).
#: Lowered from 14.0 to 10.0 to retain profitable mid-episode flushes while
#: blocking borderline late-episode cache wipes.
STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS = 10.0

#: Hard ceiling on surviving rewrite tokens for an economic stale-image flush.
#: Even on high-discount large-window routes, rewriting >32k surviving tokens
#: destroys too much warm cache late in a long turn to pay back reliably unless
#: a large stale image backlog (>=50k freed tokens) makes the rewrite pay back.
STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS = 32_000

#: Freed stale-image token threshold at which high-discount large-window routes
#: widen the economic stale-frame rewrite ceiling and breakeven horizon so
#: long visual runs still flush heavy screenshot backlogs mid-turn.
STALE_FLUSH_ECONOMIC_HIGH_FREED_TOKENS = 50_000
STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_REWRITE_TOKENS = 44_000
STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_BREAKEVEN_TURNS = 12.0

#: High-context (>=100k tokens) stale-frame economic flush tier on verified
#: high-discount large-window routes. Unlocks a mid-episode flush when a long
#: visual run crosses 100k context with >=45k freed image tokens (either >=40
#: raw frames or >=12 high-token contact-sheet frames), while staying inert on
#: all <100k sessions and capping surviving rewrite at 50k / 12-turn breakeven.
STALE_FLUSH_HIGH_CONTEXT_MIN_TOKENS = 100_000
STALE_FLUSH_HIGH_CONTEXT_MIN_FRAMES = 40
STALE_FLUSH_HIGH_CONTEXT_TOKEN_MIN_FRAMES = 12
STALE_FLUSH_HIGH_CONTEXT_MIN_FREED_TOKENS = 45_000
STALE_FLUSH_HIGH_CONTEXT_MAX_REWRITE_TOKENS = 50_000
STALE_FLUSH_HIGH_CONTEXT_MAX_BREAKEVEN_TURNS = 12.0

#: High-image economic sub-tier on verified high-discount large-window routes
#: (Gen 33 Pillar 3.3). Closes the sub-100k conversation-context gap where
#: non-GUI visual loops (e.g. 30-45 ``read``/``eval`` images sitting at ~94k-97k
#: conversation context = ~126k-129k total context) fall just below both the
#: 50-frame standard floor and the 100k measured-conversation-context floor.
STALE_FLUSH_HIGH_IMAGE_MIN_CONV_TOKENS = 60_000
STALE_FLUSH_HIGH_IMAGE_MIN_STALE_IMAGES = 24
STALE_FLUSH_HIGH_IMAGE_MIN_FREED_TOKENS = 35_000

#: Piggyback stale-text elision thresholds applied ONLY during an already-
#: triggered ``flush=True`` sweep (zero mutation while warm, zero extra cache
#: breaks). Preserves the newest 10 assistant turns verbatim and elides older
#: >=1.5 KiB text-only tool results to a 200-char head/tail + metadata stub.
PIGGYBACK_STALE_TEXT_KEEP_RECENT_TURNS = 10
PIGGYBACK_STALE_TEXT_MIN_CHARS = 1_536
PIGGYBACK_STALE_TEXT_STUB_EDGE_CHARS = 200
PIGGYBACK_STALE_TEXT_MIN_SAVED_CHARS = 1_000
#: Deep-age Pass (d) tier for older (>=20 assistant turns) eval/bash text
#: outputs (512..1535 chars) elided during an already-triggered flush=True.
PIGGYBACK_STALE_TEXT_DEEP_KEEP_RECENT_TURNS = 20
PIGGYBACK_STALE_TEXT_DEEP_MIN_CHARS = 512
PIGGYBACK_STALE_TEXT_DEEP_STUB_EDGE_CHARS = 100
PIGGYBACK_STALE_TEXT_DEEP_MIN_SAVED_CHARS = 250
_PIGGYBACK_DEEP_ELIGIBLE_TOOLS: frozenset[str] = frozenset({"eval", "bash"})
#: Pass (e): flush=True-only historical assistant tool_calls argument compaction
#: preserving the newest 15 assistant turns verbatim.
PIGGYBACK_STALE_ARGS_KEEP_RECENT_TURNS = 15
PIGGYBACK_STALE_ACTION_ARGS_MIN_CHARS = 220
PIGGYBACK_STALE_ACTION_ARGS_MIN_SAVED_CHARS = 120
PIGGYBACK_STALE_EVAL_CODE_MIN_CHARS = 500
PIGGYBACK_STALE_EVAL_CODE_MIN_SAVED_CHARS = 250
PIGGYBACK_STALE_EVAL_CODE_HEAD_CHARS = 80
PIGGYBACK_STALE_EVAL_CODE_TAIL_CHARS = 60
_PIGGYBACK_SPILL_HANDLE_RE = re.compile(r"spill://[^\s)\]>\"']+")
_PIGGYBACK_PROTECTED_TOOLS: frozenset[str] = frozenset({"skill", "todo", "no_reply"})

#: Number of unpruned, unstamped ``read`` image messages in history at which
#: excess tool-read image reclamation activates, preserving multi-page visual
#: working memory while tightly bounding long visual inspection loops. User-role
#: images without ``captured_frame`` provenance are never reclaimed.
STALE_TOOL_READ_IMAGES_TRIGGER = 12

#: Number of newest unpruned, unstamped ``read`` image messages retained when
#: :data:`STALE_TOOL_READ_IMAGES_TRIGGER` is reached.
STALE_TOOL_READ_IMAGES_KEEP = 4

#: Number of newest captures protected on the unified ``("builtin:eval",
#: "show_image")`` stream so a 3-image visual working set stays crisp while
#: older ``show_image()`` frames become reclaimable.
SHOW_IMAGE_STREAM_KEEP = 3


def _is_openai_provider(model: Any | None) -> bool:
    """Whether ``model`` names a first-party OpenAI route without importing ``providers``.

    Keeps :mod:`local_operator.compaction.pruning` import-isolated from
    ``local_operator.model`` and ``local_operator.providers``.
    """
    if model is None:
        return False
    provider = str(getattr(model, "provider", "") or "").strip().casefold()
    return provider in {"openai", "openai-device", "openai-api-key"}


def _is_openai_model_route(model: Any | None) -> bool:
    """Whether ``model`` targets an OpenAI model (direct or via an aggregator).

    Matches first-party OpenAI providers (``openai``, ``openai-device``,
    ``openai-api-key``) and aggregator routes whose ``model_id`` starts with
    ``openai/`` (e.g. ``openrouter`` + ``openai/gpt-6.2-sol``). Used for OpenAI
    vision-token calibration and large-window (>=400k) OpenAI image/wire limits.
    """
    if _is_openai_provider(model):
        return True
    if model is None:
        return False
    model_id = str(getattr(model, "model_id", "") or "").strip().casefold()
    return model_id.startswith("openai/")


def _economic_image_token_estimate(model: Any | None) -> int:
    """Fallback per-image token estimate when header dimensions cannot be sniffed."""
    if _is_openai_model_route(model):
        return OPENAI_IMAGE_TOKEN_ESTIMATE
    return IMAGE_TOKEN_ESTIMATE


_HEADER_DIM_CACHE: OrderedDict[tuple[str, int], tuple[int, int] | None] = OrderedDict()
_HEADER_DIM_CACHE_MAX = 256
_JPEG_SOF_MARKERS_PRUNING = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def _decode_b64_prefix(data: str, max_raw_bytes: int) -> bytes:
    """Decode up to ``max_raw_bytes`` from base64 ``data`` without decoding the whole image."""
    b64_chars = ((max_raw_bytes + 2) // 3) * 4
    # Over-slice slightly before stripping MIME line breaks/whitespace so
    # 76-char wrapped base64 still decodes the full ``max_raw_bytes`` prefix.
    raw_slice_len = b64_chars + (b64_chars // 32) + 64
    chunk = "".join(data[:raw_slice_len].split())[:b64_chars]
    rem = len(chunk) % 4
    if rem:
        chunk = chunk[:-rem]
    if not chunk:
        return b""
    try:
        return base64.b64decode(chunk, validate=False)
    except (ValueError, TypeError):
        return b""


def _sniff_header_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Pure-stdlib header-only PNG/JPEG/WebP/GIF dimension reader (zero Pillow)."""
    if len(raw) >= 24 and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = struct.unpack(">II", raw[16:24])
        return (width, height) if width > 0 and height > 0 else None
    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        width, height = struct.unpack("<HH", raw[6:10])
        return (width, height) if width > 0 and height > 0 else None
    if len(raw) >= 25 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8L" and raw[20] == 0x2F:
            bits = struct.unpack("<I", raw[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return (width, height) if width > 0 and height > 0 else None
        if len(raw) >= 30 and chunk == b"VP8 " and raw[23:26] == b"\x9d\x01\x2a":
            w_raw, h_raw = struct.unpack("<HH", raw[26:30])
            width, height = w_raw & 0x3FFF, h_raw & 0x3FFF
            return (width, height) if width > 0 and height > 0 else None
        if len(raw) >= 30 and chunk == b"VP8X":
            width = int.from_bytes(raw[24:27], "little") + 1
            height = int.from_bytes(raw[27:30], "little") + 1
            return (width, height) if width > 0 and height > 0 else None
        return None
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        index = 2
        end = len(raw)
        while index < end:
            if raw[index] != 0xFF:
                index += 1
                continue
            # Skip any ITU-T T.81 legal 0xFF fill bytes before the marker byte.
            while index < end and raw[index] == 0xFF:
                index += 1
            if index >= end:
                return None
            marker = raw[index]
            index += 1
            # Stop at EOI (0xD9), Start of Scan (0xDA -> entropy data), or stuffed 0x00.
            if marker in (0xD9, 0xDA, 0x00):
                return None
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if index + 2 > end:
                return None
            length = struct.unpack(">H", raw[index : index + 2])[0]
            if length < 2:
                return None
            if marker in _JPEG_SOF_MARKERS_PRUNING:
                if index + 7 > end:
                    return None
                height, width = struct.unpack(">HH", raw[index + 3 : index + 7])
                return (width, height) if width > 0 and height > 0 else None
            index += length
    return None


def _image_block_dimensions(block: ImageContent) -> tuple[int, int] | None:
    """Return memoized ``(width, height)`` parsed from ``block.data`` header bytes."""
    data = block.data
    if not isinstance(data, str) or len(data) < 16:
        return None
    cache_key = (block.source_sha256 or data[:64], len(data))
    cached = _HEADER_DIM_CACHE.get(cache_key)
    if cached is not None or cache_key in _HEADER_DIM_CACHE:
        _HEADER_DIM_CACHE.move_to_end(cache_key)
        return cached

    raw_4k = _decode_b64_prefix(data, 4096)
    dims = _sniff_header_dimensions(raw_4k)
    if dims is None and raw_4k.startswith(b"\xff\xd8") and len(data) > 5464:
        # JPEG with a large EXIF/ICC segment ahead of SOF: scan up to 64 KiB header.
        dims = _sniff_header_dimensions(_decode_b64_prefix(data, 65_536))

    _HEADER_DIM_CACHE[cache_key] = dims
    if len(_HEADER_DIM_CACHE) > _HEADER_DIM_CACHE_MAX:
        _HEADER_DIM_CACHE.popitem(last=False)
    return dims


def _block_image_token_estimate(block: ImageContent, *, is_openai: bool) -> int:
    """Estimate wire vision tokens for one ``ImageContent`` block from its header dims.

    Uses pure-stdlib header dimension sniffing (zero Pillow) so high-resolution
    screenshots (e.g. 1280x720 = 1,104 OpenAI patch tokens vs 750 flat fallback)
    are priced accurately inside economic stale-frame breakeven arithmetic.
    """
    dims = _image_block_dimensions(block)
    if dims is not None:
        width, height = dims
        if width > 0 and height > 0:
            if is_openai:
                patches = math.ceil(width / 32) * math.ceil(height / 32)
                return max(256, min(1600, int(round(1.2 * patches))))
            return max(256, min(2000, int(round((width * height) / 750.0))))
    return OPENAI_IMAGE_TOKEN_ESTIMATE if is_openai else IMAGE_TOKEN_ESTIMATE


def _is_gemini_4_or_later_model(model: Any | None) -> bool:
    """Whether ``model`` identifies a Gemini 4+ model, keeping ``model`` off import time.

    Deferred import is load-bearing: this module sits on ``compaction.pass_``
    and ``harness.render``'s import closure, both of which assert import
    isolation from ``local_operator.model`` (``test_pass_module_is_import_isolated``
    and ``tests/unit/evaluation/runner/test_isolation.py``). Short-circuiting
    non-Gemini ids avoids touching ``local_operator.model`` at runtime on
    Anthropic/OpenAI/mock models while delegating Gemini version parsing to the
    single canonical recognizer in :mod:`local_operator.model.ids`.
    """
    if model is None:
        return False
    model_id = str(getattr(model, "model_id", "") or "")
    if "gemini" not in model_id.casefold():
        return False
    from local_operator.model.ids import is_gemini_4_or_later

    return is_gemini_4_or_later(model_id)


def idle_flush_ms_for_model(model: Any | None) -> int:
    """Idle flush threshold (ms) calibrated for ``model``'s prompt-cache retention.

    Gemini 4+ on ``google-vertex`` uses :data:`GEMINI_4_VERTEX_DURABLE_IDLE_FLUSH_MS`
    (24 h); Gemini 4+ on all other providers (AI Studio, OpenRouter, Radient,
    future Google OAuth) uses :data:`GEMINI_4_DURABLE_IDLE_FLUSH_MS` (12 h).
    Every other model — including Gemini 3 / 2.5, Anthropic, OpenAI, and
    ``None`` — keeps :data:`IDLE_FLUSH_MS` (90 min).
    """
    if not _is_gemini_4_or_later_model(model):
        return IDLE_FLUSH_MS
    provider = str(getattr(model, "provider", "") or "").strip().casefold()
    if provider == "google-vertex":
        return GEMINI_4_VERTEX_DURABLE_IDLE_FLUSH_MS
    return GEMINI_4_DURABLE_IDLE_FLUSH_MS


def stale_flush_ceilings_for_model(model: Any | None) -> tuple[int, int]:
    """Return ``(max_frames, max_text_bytes)`` batch-flush ceilings for ``model``.

    Gemini 4+ models use ``(GEMINI_4_STALE_FLUSH_MAX_FRAMES,
    GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES)`` to avoid premature mid-run prefix
    breaks on 1M-window / 0.05x cache-read pricing; every other model keeps
    ``(STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES)``.
    """
    if _is_gemini_4_or_later_model(model):
        return (GEMINI_4_STALE_FLUSH_MAX_FRAMES, GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES)
    return (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES)


def stale_flush_ceilings_for_route(
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> tuple[int, int, int]:
    """Return ``(max_frames, max_text_bytes, max_request_images)`` for a route.

    Starts from :func:`stale_flush_ceilings_for_model` and
    :data:`STALE_FLUSH_MAX_REQUEST_IMAGES`. When BOTH ``context_window >=
    200_000`` AND ``0.0 < cache_read_to_write_ratio <= 0.10`` (verified >=10x
    cache write-to-read discount):

    - Large-window high-cap routes (``context_window >= 1_000_000``, or OpenAI
      direct/aggregator ``openai/*`` routes with ``context_window >= 400_000``)
      raise ceilings to ``(180, 512_000, 200)``, strictly bounded by
      :func:`provider_image_limit` less :data:`PROVIDER_IMAGE_LIMIT_MARGIN`.
    - Smaller high-discount windows (``200_000 <= context_window < 1_000_000``
      on non-OpenAI or unknown/``None`` models, or OpenAI ``< 400_000``) stay
      capped at ``(80, base_max_text_bytes, 90)`` so 200k-window Anthropic and
      unknown routes never exceed 90 images.

    :data:`STALE_FLUSH_WIRE_TRIGGER_SHARE` remains untouched. Unknown,
    unpriced, non-positive, non-finite, or low-discount routes fail closed to
    ``(base_max_frames, base_max_text_bytes, STALE_FLUSH_MAX_REQUEST_IMAGES)``
    so unverified routes never drift above legacy bounds.
    """
    base_max_frames, base_max_text_bytes = stale_flush_ceilings_for_model(model)
    if (
        context_window is not None
        and context_window >= STALE_FLUSH_HIGH_DISCOUNT_MIN_WINDOW
        and cache_read_to_write_ratio is not None
        and math.isfinite(cache_read_to_write_ratio)
        and 0.0
        < cache_read_to_write_ratio
        <= STALE_FLUSH_HIGH_DISCOUNT_RATIO + _STALE_FLUSH_RATIO_EPSILON
    ):
        effective_provider_limit = provider_image_limit(context_window, model=model)
        is_large_window = context_window >= PROVIDER_IMAGE_LIMIT_LARGE_WINDOW_MIN or (
            context_window >= STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN and _is_openai_model_route(model)
        )
        if is_large_window:
            safe_provider_cap = max(
                STALE_FLUSH_MAX_REQUEST_IMAGES,
                min(
                    effective_provider_limit - PROVIDER_IMAGE_LIMIT_MARGIN,
                    STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
                ),
            )
            max_frames = max(
                base_max_frames,
                min(STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES, safe_provider_cap),
            )
            max_text_bytes = max(
                base_max_text_bytes,
                STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
            )
            return (max_frames, max_text_bytes, safe_provider_cap)
        safe_provider_cap = max(
            STALE_FLUSH_MAX_REQUEST_IMAGES,
            min(
                effective_provider_limit - PROVIDER_IMAGE_LIMIT_MARGIN,
                STALE_FLUSH_HIGH_DISCOUNT_MAX_REQUEST_IMAGES,
            ),
        )
        max_frames = max(
            base_max_frames,
            min(STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES, safe_provider_cap),
        )
        return (max_frames, base_max_text_bytes, safe_provider_cap)
    return (base_max_frames, base_max_text_bytes, STALE_FLUSH_MAX_REQUEST_IMAGES)


def stale_flush_wire_trigger_share_for_route(
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> float:
    """Return the stale-flush wire-byte share of ``wire_bytes_trigger`` for a route.

    Uses the exact same verified >=10x cache-discount + large-window gate as
    :func:`stale_flush_ceilings_for_route`:

    - ``0.85`` (:data:`STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE`) on
      verified high-discount large-window routes (``context_window >= 1_000_000``
      or OpenAI direct/aggregator ``openai/*`` with ``context_window >= 400_000``);
    - ``0.65`` (:data:`STALE_FLUSH_WIRE_TRIGGER_SHARE`) on every other route
      (small windows, unverified/unpriced, non-finite, or low-discount routes).
    """
    if (
        context_window is not None
        and context_window >= STALE_FLUSH_HIGH_DISCOUNT_MIN_WINDOW
        and cache_read_to_write_ratio is not None
        and math.isfinite(cache_read_to_write_ratio)
        and 0.0
        < cache_read_to_write_ratio
        <= STALE_FLUSH_HIGH_DISCOUNT_RATIO + _STALE_FLUSH_RATIO_EPSILON
    ):
        is_large_window = context_window >= PROVIDER_IMAGE_LIMIT_LARGE_WINDOW_MIN or (
            context_window >= STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN and _is_openai_model_route(model)
        )
        if is_large_window:
            return STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE
    return STALE_FLUSH_WIRE_TRIGGER_SHARE


def count_frame_messages(messages: Sequence[Message]) -> int:
    """How many messages still carry at least one image block.

    This is the unit :func:`prune_stale_frames` keeps and the unit a
    screen-driving caller budgets its rebuild cadence in (one observation =
    one message = one frame in the runner's history), so both count the same
    thing.
    """
    return sum(1 for message in messages if _has_frame(message))


def _has_frame(message: Message) -> bool:
    return any(isinstance(block, ImageContent) for block in message.content)


def _without_frames(
    content: Sequence[Content],
    *,
    index: int = 0,
    reclaimable: Collection[tuple[int, int]] | None = None,
) -> list[Content]:
    """``content`` with every image replaced by ONE notice.

    Consecutive images collapse into a single notice rather than one each: a
    message that carried three views of a surface reads as "a screenshot was
    here", not as three lines of the same boilerplate, and the point of the
    prune is to spend fewer tokens on the past, not to spend them on notices.

    ``reclaimable`` narrows which image blocks may be replaced at all: when
    given, a block is a candidate only when its ``(index, content position)``
    is listed -- the coordinates :func:`partition_captures` reports, so the
    prune and the epoch elision agree block for block about what is
    superseded. ``None`` keeps the legacy every-image contract for callers
    that manage protection themselves.
    """
    out: list[Content] = []
    for position, block in enumerate(content):
        if isinstance(block, ImageContent):
            if reclaimable is not None and (index, position) not in reclaimable:
                out.append(block)
                continue
            if out and isinstance(out[-1], TextContent) and out[-1].text == STALE_FRAME_NOTICE:
                continue
            out.append(TextContent(text=STALE_FRAME_NOTICE))
        else:
            out.append(block)
    return out


def prune_stale_frames(
    messages: Sequence[Message],
    *,
    keep_recent_frames: int,
    reclaimable: Collection[tuple[int, int]] | None = None,
) -> tuple[list[Message], int]:
    """Replace every image except those in the newest ``keep_recent_frames``
    frame-bearing messages with :data:`STALE_FRAME_NOTICE`.

    Returns ``(messages, frames_dropped)`` where ``messages`` is a NEW list:
    messages that lose a frame are COPIED (``model_copy``) with the replaced
    content, and every other message is reused by identity. That split is the
    contract a prompt-cache-aware caller relies on. The session's tool-output
    prune blanks in place because the session owns its messages outright; the
    episode runner's history is a sent prefix whose identity IS the proof that
    a message was not rewritten, so it must be able to tell "untouched" from
    "rewritten" by ``is``. Copying the victims and reusing the rest gives it
    that, and gives the session (which does not care) the same result.

    No message is ever removed, so the user/assistant alternation and every
    tool pairing survive. ``frames_dropped`` counts image blocks replaced, not
    messages touched. ``keep_recent_frames`` counts frame-bearing MESSAGES
    from the end, so a message with two frames costs one slot.

    There is deliberately no cadence knob here: WHEN to prune is the caller's
    decision (the runner rebuilds its whole prefix on a frame budget, the
    session would do it inside a compaction pass) and encoding a frontier
    here would make two callers disagree about it.

    ``reclaimable`` gates WHICH blocks the prune may replace, in
    :func:`partition_captures` coordinates: the render fallback passes the
    superseded-capture set, so user uploads, unknown images and every
    stream's latest capture survive the hard-wire shed exactly as they
    survive the epoch elision. ``None`` keeps the legacy every-image
    contract for callers that own protection themselves.
    """
    if keep_recent_frames < 0:
        raise ValueError("keep_recent_frames must be non-negative")
    # Walk from the end: the newest ``keep_recent_frames`` frame-bearing
    # messages are kept verbatim; any older message loses only the image
    # blocks ``reclaimable`` admits (all of them under the legacy default).
    remaining = keep_recent_frames
    out: list[Message] = []
    dropped = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not _has_frame(message):
            out.append(message)
            continue
        if remaining > 0:
            remaining -= 1
            out.append(message)
            continue
        replaced_count = sum(
            1
            for position, block in enumerate(message.content)
            if isinstance(block, ImageContent)
            and (reclaimable is None or (index, position) in reclaimable)
        )
        if replaced_count == 0:
            out.append(message)
            continue
        dropped += replaced_count
        # A copy rather than in-place mutation, so the caller's identity test
        # (see the docstring) holds; ``model_copy`` keeps the id, which is
        # what the token-estimate cache is keyed on, so invalidate it.
        replaced = message.model_copy(
            update={
                "content": _without_frames(message.content, index=index, reclaimable=reclaimable)
            }
        )
        invalidate_message_cache(replaced)
        out.append(replaced)
    out.reverse()
    return out, dropped


def downscale_stale_frames(
    messages: Sequence[Message],
    *,
    keep_recent_frames: int,
    max_edge: int,
    reclaimable: Collection[tuple[int, int]] | None = None,
) -> tuple[list[Message], int]:
    """Replace every image except those in the newest ``keep_recent_frames``
    frame-bearing messages with a smaller re-rendering bounded to ``max_edge``.

    The fidelity-preserving sibling of :func:`prune_stale_frames`: same walk,
    same copy/identity contract (messages that lose bytes are COPIED so a
    caller holding the original can still tell untouched from rewritten by
    ``is``; every other message is reused by identity), same guarantee that no
    message is ever removed. The difference is what happens to the old frame —
    the prune replaces it with :data:`STALE_FRAME_NOTICE`, this replaces it
    with a smaller copy of itself. A notice is information destroyed; a
    smaller frame is information concentrated, and keeping every block in
    place preserves the history's SHAPE, which is what the model's ability to
    reference earlier observations (and a prompt cache's prefix) both rest on.

    A block the transform cannot shrink (undecodable, or the rung cannot beat
    its current bytes) is left EXACTLY as it was: shrinking history must never
    be able to destroy context on its own, so the fallback is always the
    original bytes. ``max_edge`` is a concrete rung, not a policy — WHEN to
    downscale and how far to walk is :func:`fit_frames_to_wire_budget`'s
    decision, so the two callers of a downscale cannot disagree about the
    frontier.

    Returns ``(messages, frames_downscaled)``; ``frames_downscaled`` counts
    image blocks whose bytes were replaced, not messages touched.
    ``keep_recent_frames`` counts frame-bearing MESSAGES from the end, so a
    message with two frames costs one slot (the same unit the prune uses).

    ``reclaimable`` gates WHICH blocks are re-rendered, in
    :func:`partition_captures` coordinates -- the same protection contract
    :func:`prune_stale_frames` documents. ``None`` keeps the legacy
    every-image contract; the render fallback passes the superseded-capture
    set so protected pixels are never re-rendered by this walk.
    """
    # Imported HERE, not at module scope, and the placement is load-bearing:
    # this module sits on the shared renderer's import closure
    # (``harness.render`` -> ``compaction.api`` -> this file), and a benchmark
    # episode importing that renderer must not drag the application in —
    # ``local_operator.imaging`` is explicitly on the episode denylist
    # (tests/unit/evaluation/runner/test_isolation.py). The downscale itself
    # only ever runs on the session side, where the decode is wanted.
    from local_operator.imaging import downscale_context_frame

    if keep_recent_frames < 0:
        raise ValueError("keep_recent_frames must be non-negative")
    remaining = keep_recent_frames
    out: list[Message] = []
    downscaled = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not _has_frame(message):
            out.append(message)
            continue
        if remaining > 0:
            remaining -= 1
            out.append(message)
            continue
        content: list[Content] = []
        changed = False
        for position, block in enumerate(message.content):
            if isinstance(block, ImageContent):
                if reclaimable is not None and (index, position) not in reclaimable:
                    content.append(block)
                    continue
                shrunk = downscale_context_frame(block.data, block.mime_type, max_edge=max_edge)
                if shrunk is not None:
                    data, mime_type = shrunk
                    block = block.model_copy(update={"data": data, "mime_type": mime_type})
                    changed = True
                    downscaled += 1
            content.append(block)
        if changed:
            # A copy rather than in-place mutation, so the caller's identity
            # test (see the docstring) holds; ``model_copy`` keeps the id,
            # which is what the token-estimate cache is keyed on, so
            # invalidate it — the same dance ``prune_stale_frames`` does.
            replaced = message.model_copy(update={"content": content})
            invalidate_message_cache(replaced)
            out.append(replaced)
        else:
            out.append(message)
    out.reverse()
    return out, downscaled


def shed_frames_to_wire_budget(
    messages: Sequence[Message],
    *,
    budget: int,
    reclaimable: Collection[tuple[int, int]] | None = None,
) -> tuple[list[Message], int]:
    """Replace the OLDEST frames with notices until the request fits ``budget``
    bytes, keeping as many recent frames as possible.

    The last-resort transport guard, and the DROP step of
    :func:`fit_frames_to_wire_budget` (which downscales context frames first
    and calls this only when none of its rungs fit). Ordinary compaction
    decides what to keep by *context* value; this decides by whether the
    provider will accept the request at all, which is a different and strictly
    narrower question — so it engages only when the payload is already over a
    ceiling set below the provider's cap, and does nothing at all below it.
    The early return is not an optimisation detail: it is the guarantee that
    every session under budget behaves byte-identically to one without this
    function.

    Built on :func:`prune_stale_frames` rather than as a second
    frame-dropping primitive, so there is ONE definition of "which frames are
    recent" and one set of copy/identity semantics. That also means no message
    is ever removed — user/assistant alternation and tool pairings survive
    untouched, which a transport guard running on arbitrary history must
    guarantee, since it cannot know what is mid-tool-call.

    The loop mirrors ``_shed_stale_turns`` in the evaluation runner's provider
    client: walk the keep count DOWN and stop when a step frees nothing.
    Termination is structural — ``keep`` strictly decreases toward 0, and
    ``keep=0`` drops every image there is that ``reclaimable`` admits — so a
    payload still over budget with no eligible images left exits rather than
    spinning. That residual case is real: a text-only history, or one whose
    remaining images are all protected, cannot be shed here, and the caller
    must be prepared for "still over" rather than assuming success (this is
    what the byte-side auto-continue band checks).

    ``reclaimable`` carries the same protection gate
    :func:`prune_stale_frames` documents; the render fallback passes the
    superseded-capture set so the shed can never drop user uploads, unknown
    images or a stream's latest capture.

    Sheds the FEWEST frames that fit, not a fixed count, because every frame
    dropped is evidence the user may still need. Returns ``(messages,
    frames_dropped)``; ``frames_dropped`` is 0 and the input list is returned
    unchanged when nothing was over budget.
    """
    if budget <= 0:
        return list(messages), 0
    if estimate_wire_bytes(messages) <= budget:
        return list(messages), 0

    keep = count_frame_messages(messages)
    working = list(messages)
    dropped = 0
    while keep > 0:
        keep -= 1
        candidate, candidate_dropped = prune_stale_frames(
            messages, keep_recent_frames=keep, reclaimable=reclaimable
        )
        if candidate_dropped <= dropped:
            # This step freed nothing new; another turn of the loop cannot
            # either, since the keep count only shrinks.
            break
        working, dropped = candidate, candidate_dropped
        if estimate_wire_bytes(working) <= budget:
            break
    return working, dropped


def fit_frames_to_wire_budget(
    messages: Sequence[Message], *, budget: int, keep_recent_frames: int = 1
) -> tuple[list[Message], int, int, int | None]:
    """Fit the request under ``budget`` by DOWNSCALING context frames first
    and shedding the oldest only as the last resort.

    The byte ladder every wire-history path runs, ordered by how much visual
    history each step costs the user:

    1. Replace every frame older than the newest ``keep_recent_frames``
       frame-bearing messages with a downscaled re-rendering
       (:func:`downscale_stale_frames`), walking
       :data:`~local_operator.imaging.IMAGE_CONTEXT_EDGES` from its widest
       rung and stopping at the first rung that fits. The newest frame keeps
       full fidelity — it is the one the model is reasoning about (and, for
       screen-driving callers, clicking on) — while every older frame keeps
       its place in the conversation as reference. This is deliberately NOT
       ``SESSION_KEEP_RECENT_FRAMES`` (2): that constant governs the
       browser-sweep's DROP rule, where a blanked frame cannot be consulted at
       all and the window therefore has to be wider; a downscale keeps every
       frame, so it protects exactly the one that is a live target.
    2. When no rung fits with the newest protected, walk the SAME ladder again
       with nothing exempt (``keep_recent_frames=0``): the newest frame is
       allowed to descend rather than being exempt from it, so the session
       keeps a degraded view instead of losing the view entirely. It is the
       LAST thing sacrificed — every older frame already sits at the tightest
       rung step 1 reached before this step renders it — and it descends only
       as far as the fit requires: first fit from the widest rung, rendered
       from the original bytes exactly as step 1 does. Without this step the
       protection was absolute at the boundary and the drop path engaged
       first: one 670 KB frame against a 250 KB budget dropped every frame —
       the model saw 0 image blocks — although the frame's own ≤768 rung is
       165 KB and fits, and a six-frame context dropped five frames where
       rendering all six at ≤512 fits in 344 KB. A screen-driving turn went
       blind while a degraded view of the screen was one rung away.
    3. Only when even the tightest unprotected rung is over budget, hand the
       tightest candidate to the existing
       :func:`shed_frames_to_wire_budget`, whose minimal-drop loop stays the
       backstop.

    PROTECTION, the shared-image-compaction contract: steps 1 and 3 degrade
    only SUPERSEDED captures -- the same set the epoch elision consumes
    (:func:`partition_captures`) -- so user uploads, unknown images and every
    stream's latest capture are never resized or dropped by them; a still-over
    return with nothing eligible is the honest disposition rather than silent
    loss. Step 2's descent of the newest frame is the remaining OPEN boundary
    (see the in-body note).

    WHY DOWNSCALE FIRST, stated as the failure it repairs: the shed's steady
    state on a long screenshot session is one MORE frame dropped per turn
    (each new frame costs bytes, so the minimum shed to fit grows by one)
    with every request still pinned at the ceiling — the model loses visual
    context frame by frame while the wire never gets cheaper. Downscaling is
    the fix that failure could not reach: a context frame re-renders to a
    fraction of its bytes at the first rung (measured on a real 1280x720
    code-UI capture: 304 KB → 106 KB), so the whole history fits where only a
    handful of full-size frames did. And because each frame's replacement is
    deterministic and memoized per ``(bytes, rung)``, a frame's bytes change
    at most once per rung it renders at — the turn it stops being the newest
    frame, again only on a rung step in either direction, and under step 2 the turn the
    newest itself first has to descend (at most three changes across the
    ladder) — so the provider's prompt-cache prefix is rewritten at most once
    per rung transition rather than churned on every render. A growing session
    normally steps frames down; the descent entry (step 2) can also step older
    frames one rung UP when it lands on a rung wider than the one step 1 had
    reached — a bounded one-off, not per-turn churn. An episode whose step 1
    fits renders every frame's bytes exactly as it did before step 2 existed:
    step 2 only widens the set the same walk applies to, below that boundary.

    Driven by the SAME ``budget`` the shed was driven by (the number
    ``resolve_wire_bytes_budget`` resolves; the render seam and the
    compaction trigger already agree on it) — deliberately not a second knob,
    and not a second resolver.

    The under-budget guarantee is inherited unchanged: when the request
    already fits, or ``budget`` is non-positive, every element of the input
    is returned by identity and both counts are 0, so a session under budget
    behaves byte-identically to one predating this function.

    Cost, stated because this runs at the render seam: the rung walk decodes
    each stale frame once per ``(frame, rung)`` per PROCESS (memoized in
    ``imaging._CONTEXT_FRAME_CACHE``, exactly like the repair path); later
    renders pay a base64 decode and a digest lookup per block. A session over
    budget is already paying multiples of that in request bytes.

    Returns ``(messages, frames_downscaled, frames_dropped, rung)``, where
    ``rung`` is the long-edge rung every re-rendered frame settled at —
    ``None`` when nothing was downscaled — so the render seam's diagnostic can
    name how aggressive the re-render was. ``frames_downscaled`` counts the
    re-rendered blocks of whichever walk settled the request, so it includes
    the newest frame when step 2 settled it.
    """
    # Imported HERE for the reason ``downscale_stale_frames`` documents: a
    # module-scope import would put ``local_operator.imaging`` on the import
    # closure of the shared renderer an episode imports.
    from local_operator.imaging import IMAGE_CONTEXT_EDGES

    if budget <= 0:
        return list(messages), 0, 0, None
    # No image: no rung can change the result; skip the wire estimate.
    if not any(_has_frame(message) for message in messages):
        return list(messages), 0, 0, None
    if estimate_wire_bytes(messages) <= budget:
        return list(messages), 0, 0, None
    # The render fallback obeys the SAME protection rules as the epoch
    # elision: steps 1 and 3 may degrade only SUPERSEDED captures -- user
    # uploads, unknown images and every stream's latest capture are
    # unreachable, so the hard-wire path cannot quietly lose what the epoch
    # guaranteed. The terminal descent (step 2) deliberately keeps the
    # pre-existing last-resort for the newest frame: a provider refusal is
    # worse than a degraded view it alone can prevent, and replacing that
    # with the absolute "latest captures are never resized" contract (plus
    # its typed pre-dispatch transport-limit disposition) is an OPEN
    # boundary with the architect rather than something improvised here.
    partition = partition_captures(messages)
    reclaimable = frozenset(
        (capture.message_index, capture.content_index) for capture in partition.reclaimable
    )
    working: list[Message] = list(messages)
    downscaled_total = 0
    for edge in IMAGE_CONTEXT_EDGES:
        candidate, downscaled = downscale_stale_frames(
            messages,
            keep_recent_frames=keep_recent_frames,
            max_edge=edge,
            reclaimable=reclaimable,
        )
        working, downscaled_total = candidate, downscaled
        if estimate_wire_bytes(working) <= budget:
            return working, downscaled_total, 0, edge
    # Step 2 (see the docstring): the same ladder with the newest frame's
    # exemption removed, reached only when no protected rung fits so the
    # common path never pays for it. Deliberately NOT gated by
    # ``reclaimable`` -- see the open-boundary note above. Run from the
    # ORIGINAL ``messages`` — like
    # every rung above — so a replacement stays the deterministic, memoized
    # function of (bytes, rung) the prompt-cache argument rests on.
    for edge in IMAGE_CONTEXT_EDGES:
        candidate, downscaled = downscale_stale_frames(
            messages, keep_recent_frames=0, max_edge=edge
        )
        working, downscaled_total = candidate, downscaled
        if estimate_wire_bytes(working) <= budget:
            return working, downscaled_total, 0, edge
    working, dropped = shed_frames_to_wire_budget(working, budget=budget, reclaimable=reclaimable)
    return working, downscaled_total, dropped, IMAGE_CONTEXT_EDGES[-1]


@dataclass(frozen=True)
class CaptureElision:
    """One reclaimable image block, addressed in the SOURCE message list.

    Coordinates are source coordinates -- message index in the sequence and
    content index inside that message's ``content`` -- so a commit or a
    replay applies the same projection to the same source without carrying
    copies of the image anywhere.
    """

    message_index: int
    content_index: int
    stream_id: str
    revision_id: str
    producer_scope: str


@dataclass(frozen=True)
class CapturePartition:
    """Which image blocks an epoch may reclaim, and which are untouchable.

    ``reclaimable`` is ordered OLDEST FIRST by canonical arrival, so a
    consumer that must clear a byte band consumes a prefix of it -- the same
    prefix on every run over the same source, which is what makes the
    projection reproducible without a second registry. ``protected`` is
    informational (evidence counts and tests): it lists absent-metadata
    images first, then each stream's latest capture.
    """

    reclaimable: tuple[CaptureElision, ...]
    protected: tuple[tuple[int, int], ...]


def partition_captures(messages: Sequence[Message]) -> CapturePartition:
    """Split image blocks into latest captures vs SUPERSEDED captures.

    WHY. Image bytes dominate transport pressure, but until capture
    provenance existed no image was distinguishable from any other, so the
    only safe move was nothing -- and every image a session ever saw stayed
    on the wire. This is the selection half of the fix: a pure, metadata-only
    reading of the source that names exactly which blocks a later step MAY
    reclaim and leaves everything else PROTECTED.

    Rules, all deliberate:

    - Every image WITHOUT capture provenance is protected: user uploads,
      unknown images and legacy rows. Absence is not "probably a frame";
      the safe reading of an unannotated image is retention.
    - The LATEST capture for each ``(producer_scope, stream_id)`` is
      protected -- the current pixels of every stream survive pressure,
      including streams that have not been updated recently.
    - An older capture is reclaimable IFF a newer capture of the SAME
      ``(producer_scope, stream_id)`` exists. Supersession is strict: another
      producer's claim never supersedes this producer's captures, even with
      identical stream/revision strings.
    - Ordering is canonical arrival (message order), never a revision sort:
      the ids are bounded opaque strings with no ordered meaning, and a
      producer's invented revision numbers must not reorder what history
      says arrived first.

    Pure metadata: no mutation, no copies, no decoding -- the caller decides
    HOW MUCH of ``reclaimable`` to consume against the byte band, and the
    result is deterministic for a given source.
    """
    protected: list[tuple[int, int]] = []
    annotated: list[tuple[tuple[int, int], CapturedFrame]] = []
    for message_index, message in enumerate(messages):
        for content_index, block in enumerate(message.content):
            if not isinstance(block, ImageContent):
                continue
            frame = block.captured_frame
            address = (message_index, content_index)
            if frame is None:
                protected.append(address)
            else:
                annotated.append((address, frame))

    # Keep the newest capture per (scope, stream) — or newest
    # SHOW_IMAGE_STREAM_KEEP (2) captures on the unified ("builtin:eval",
    # "show_image") stream — computed over the annotated subset only, so an
    # unannotated image between two captures cannot become anyone's "latest".
    stream_indices: dict[tuple[str, str], list[int]] = {}
    for index, (_address, frame) in enumerate(annotated):
        key = (frame.producer_scope, frame.stream_id)
        stream_indices.setdefault(key, []).append(index)

    protected_annotated_indices: set[int] = set()
    for key, indices in stream_indices.items():
        keep_count = SHOW_IMAGE_STREAM_KEEP if key == ("builtin:eval", "show_image") else 1
        protected_annotated_indices.update(indices[-keep_count:])

    reclaimable: list[CaptureElision] = []
    for index, (address, frame) in enumerate(annotated):
        if index in protected_annotated_indices:
            protected.append(address)
            continue
        reclaimable.append(
            CaptureElision(
                message_index=address[0],
                content_index=address[1],
                stream_id=frame.stream_id,
                revision_id=frame.revision_id,
                producer_scope=frame.producer_scope,
            )
        )
    return CapturePartition(reclaimable=tuple(reclaimable), protected=tuple(protected))


def _elide_capture_prefix(
    messages: Sequence[Message],
    candidates: Sequence[CaptureElision],
    *,
    fit_budget: int | None = None,
    limit: int | None = None,
) -> tuple[list[Message], tuple[CaptureElision, ...]]:
    """Apply a deterministic prefix of ``candidates``; ONE elision algorithm.

    Shared by the byte-band rung (:func:`reclaim_captures_to_wire_budget`)
    and the replay watermark (:func:`apply_capture_elisions`) so projection
    and replay can never drift into two opinions about what an epoch elided.

    - ``fit_budget``: stop as soon as the estimate is at or below it.
    - ``limit``: apply exactly this many eligible elisions (deterministic
      skips do not count toward it).
    - Neither: apply every eligible elision.

    ``candidates`` must come from :func:`partition_captures` over the SAME
    ``messages``; addresses resolve through the source block objects by
    identity, and the never-empty guard skips rather than ever producing an
    empty content list. Sources are never mutated: only elided messages are
    rebuilt as copies.

    Returns ``(messages, elided_candidates)`` -- the candidates ACTUALLY
    elided, in elision order, so a caller can persist their stable addresses
    and a replay can elide exactly those blocks instead of re-deriving a
    candidate prefix: a later turn can retro-supersede a capture the pass
    protected, which reorders the candidate list a count-replay would walk
    (reviewer round 1, C1).
    """
    working = list(messages)
    contents: dict[int, list[Content]] = {}
    elided: list[CaptureElision] = []
    for candidate in candidates:
        if limit is not None and len(elided) >= limit:
            break
        message_index = candidate.message_index
        content = contents.get(message_index)
        if content is None:
            content = list(messages[message_index].content)
            contents[message_index] = content
        # Identity, not equality: two captures may compare equal by VALUE, and
        # earlier elisions from the same message shift positions -- so the
        # SOURCE address is resolved through the original block object.
        block = messages[message_index].content[candidate.content_index]
        if not any(item is block for item in content):
            continue
        if len(content) <= 1:
            # Never-empty guard (see :func:`reclaim_captures_to_wire_budget`);
            # deterministic skip.
            continue
        content[:] = [item for item in content if item is not block]
        working[message_index] = messages[message_index].model_copy(
            update={"content": list(content)}
        )
        elided.append(candidate)
        if fit_budget is not None and estimate_wire_bytes(working) <= fit_budget:
            break
    return working, tuple(elided)


def capture_elision_entry(
    messages: Sequence[Message], capture: CaptureElision
) -> tuple[str, str, str, int]:
    """The persistable address of an elided capture, with its occurrence ordinal.

    Identity alone cannot name a block when a producer repeated a claim: the
    never-empty guard can elide the SECOND occurrence while leaving the
    first, and a first-k replay match would then hit the skipped one and
    under-elide (reviewer round 1, C2). The ordinal -- how many
    same-identity blocks precede this one in canonical arrival order --
    disambiguates without any image bytes or a second registry, and both the
    live and the replay walk count it the same way: message order, block
    order.
    """
    ordinal = 0
    for message_index, message in enumerate(messages):
        for content_index, block in enumerate(message.content):
            if not isinstance(block, ImageContent):
                continue
            frame = block.captured_frame
            if frame is None:
                continue
            if (frame.producer_scope, frame.stream_id, frame.revision_id) != (
                capture.producer_scope,
                capture.stream_id,
                capture.revision_id,
            ):
                continue
            if message_index == capture.message_index and content_index == capture.content_index:
                return (capture.producer_scope, capture.stream_id, capture.revision_id, ordinal)
            ordinal += 1
    # Unreachable for a candidate that came from the same ``messages`` (the
    # walk above visits it); the fallback keeps the entry well-formed rather
    # than raising inside a pass.
    return (capture.producer_scope, capture.stream_id, capture.revision_id, ordinal)


def apply_capture_elisions(
    messages: Sequence[Message], *, identities: Sequence[tuple[str, str, str, int]]
) -> tuple[list[Message], tuple[CaptureElision, ...]]:
    """Reapply a RECORDED elision set to ``messages`` (replay side).

    The compaction record persists WHICH captures an epoch elided -- their
    stable harness-stamped addresses ``(producer_scope, stream_id,
    revision_id)`` plus each block's occurrence ordinal (see
    :func:`capture_elision_entry`) -- and replay elides exactly those blocks.
    Deliberately NOT a count re-derived at replay time: a later turn can
    retro-supersede a capture the pass protected, so the candidate order
    over the whole segment is not the order the pass saw, and a first-N walk
    would drop a block the live session kept and resurrect one it elided
    (reviewer round 1, C1). The ordinal disambiguates at block granularity
    for the same reason: the never-empty guard can skip a duplicate
    identity's first occurrence and the live pass elide the second, which a
    first-k match would replay against the wrong block (reviewer round 1,
    C2).

    Same never-empty skip and copy/identity semantics as the live rung,
    through the ONE :func:`_elide_capture_prefix` core. ``identities`` empty
    returns the input list untouched.
    """
    if not identities:
        return list(messages), ()
    recorded = {
        (producer_scope, stream_id, revision_id, ordinal)
        for producer_scope, stream_id, revision_id, ordinal in identities
    }
    ordinal_of: dict[tuple[str, str, str], int] = {}
    targets: list[CaptureElision] = []
    for message_index, message in enumerate(messages):
        for content_index, block in enumerate(message.content):
            if not isinstance(block, ImageContent):
                continue
            frame = block.captured_frame
            if frame is None:
                continue
            identity = (frame.producer_scope, frame.stream_id, frame.revision_id)
            ordinal = ordinal_of.get(identity, 0)
            ordinal_of[identity] = ordinal + 1
            if (*identity, ordinal) in recorded:
                targets.append(
                    CaptureElision(
                        message_index=message_index,
                        content_index=content_index,
                        stream_id=frame.stream_id,
                        revision_id=frame.revision_id,
                        producer_scope=frame.producer_scope,
                    )
                )
    if not targets:
        return list(messages), ()
    return _elide_capture_prefix(messages, targets)


def reclaim_captures_to_wire_budget(
    messages: Sequence[Message], *, budget: int
) -> tuple[list[Message], tuple[CaptureElision, ...]]:
    """Elide SUPERSEDED captures, oldest first, until the request fits ``budget``.

    The FIRST recovery rung for image byte pressure, and deliberately the
    narrowest one: it consumes only a prefix of :func:`partition_captures`'
    ``reclaimable`` list -- captures a producer superseded, carrying harness
    provenance -- and never touches unannotated images, any stream's LATEST
    capture, text blocks, or tool pairing. General frame shedding
    (:func:`shed_frames_to_wire_budget`) stays a separate, later rung for the
    pressure this cannot clear. The caller derives ``budget`` (the byte
    ceiling to land at-or-below) from the wire trigger and its landing band
    (``thresholds.wire_landing_bytes``), which is never above the line the
    auto-continue gate accepts (``cleared_wire_headroom``), so both sides
    measure with ONE ruler.

    Behaviour mirrors the shed rung in the ways that matter:

    - Early return: at or under ``budget`` nothing is recomputed and the
      input list is returned, so every session under budget behaves
      byte-identically to one without this function.
    - Oldest first, deterministic: elisions follow the partition's
      canonical-arrival order, so the same source consumed by the same
      budget produces the same elided set -- which the caller persists as
      stable ADDRESSES so replay re-applies exactly it.
    - A block is never elided if it is its message's ONLY remaining block:
      an empty content list breaks wire and transcript invariants, and the
      skip is itself deterministic (the next-oldest eligible elision is
      tried). If the eligible elisions cannot clear the budget the function
      returns without pretending: the caller re-measures and records "no
      eligible relief" rather than a fabricated success.

    Elision REMOVES the block from the projected copy; the source message
    objects stay untouched.

    Returns ``(messages, elided_captures)`` -- the candidates actually
    elided, in elision order (their addresses are what a record persists);
    the tuple is empty and the input list is returned when nothing was over
    budget or nothing eligible could run.
    """
    if budget <= 0:
        return list(messages), ()
    if estimate_wire_bytes(messages) <= budget:
        return list(messages), ()

    candidates = partition_captures(messages).reclaimable
    if not candidates:
        return list(messages), ()
    return _elide_capture_prefix(messages, candidates, fit_budget=budget)


def compute_suffix_tokens(messages: Sequence[Message]) -> list[int]:
    """Per-index sum of estimated tokens of all messages strictly AFTER it.

    ``suffix[i]`` is exactly how much prompt-cache content the provider must
    re-write if ``messages[i]`` is mutated in place. Computed with a reversed
    accumulation in O(n).
    """
    suffix = [0] * len(messages)
    accumulated = 0
    for i in range(len(messages) - 1, -1, -1):
        suffix[i] = accumulated
        accumulated += estimate_tokens(messages[i])
    return suffix


def _sent_prefix_end(messages: Sequence[Message]) -> int:
    """Index of the newest assistant message: everything before it was SENT.

    An assistant message exists only because a request carrying every message
    before it reached the provider, so those messages may sit under a live
    prompt-cache entry. Anything after it (the tool batch that just landed,
    a new user turn) has never been sent, and mutating it costs no cache.
    ``0`` when there is no assistant message yet: nothing has been answered,
    so nothing is known to be cached.

    Structural on purpose: the sweep cannot see marker placement or TTLs (those
    are per-provider wire decisions), but "was sent" is exactly the property a
    cache entry depends on, and it holds for every provider.
    """
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "assistant":
            return index
    return 0


class _UnsetType:
    """Sentinel distinguishing an omitted ``reclaimable`` arg from ``None``."""


_UNSET = _UnsetType()


def _excess_tool_read_image_positions(
    messages: Sequence[Message],
) -> frozenset[tuple[int, int]]:
    """Reclaimable image coordinates when unstamped ``read``/``eval`` images pile up.

    Unstamped ``read`` and ``eval`` (e.g. ``show_image()``) images
    (``captured_frame is None``) stay protected below
    :data:`STALE_TOOL_READ_IMAGES_TRIGGER` so reference images survive alongside
    screen captures (or in sessions without browser/MCP capture). Once a history
    accumulates at least :data:`STALE_TOOL_READ_IMAGES_TRIGGER` prunable,
    non-pruned, non-marker ``role == "tool"``, ``tool_name in ("read", "eval")``
    messages carrying unstamped images (each meeting :data:`MIN_PRUNE_TOKENS`),
    all but the newest :data:`STALE_TOOL_READ_IMAGES_KEEP` such messages become
    reclaimable. User-role images and other tool images are never touched.
    """
    eligible: list[list[tuple[int, int]]] = []
    for index, message in enumerate(messages):
        if message.role != "tool" or message.tool_name not in ("read", "eval"):
            continue
        if not _is_prunable(message) or _is_pruned(message) or marker_exists([message]):
            continue
        coords = [
            (index, position)
            for position, block in enumerate(message.content)
            if isinstance(block, ImageContent) and block.captured_frame is None
        ]
        if not coords:
            continue
        if estimate_tokens(message) < MIN_PRUNE_TOKENS:
            continue
        eligible.append(coords)
    total_eligible_images = sum(len(coords) for coords in eligible)
    if len(eligible) < STALE_TOOL_READ_IMAGES_TRIGGER and not (
        total_eligible_images >= STALE_TOOL_READ_IMAGES_TRIGGER
        and len(eligible) > STALE_TOOL_READ_IMAGES_KEEP
    ):
        return frozenset()
    reclaim_messages = (
        eligible[:-STALE_TOOL_READ_IMAGES_KEEP] if STALE_TOOL_READ_IMAGES_KEEP > 0 else eligible
    )
    return frozenset(coord for coords in reclaim_messages for coord in coords)


def _reclaimable_frame_positions(
    messages: Sequence[Message],
) -> frozenset[tuple[int, int]] | None:
    """Superseded capture coordinates in ``messages``, or ``None`` for legacy mode.

    WHY THIS SPLIT EXISTS. Legacy browser-only sessions capture screenshots
    through ``browser`` (writing a file) and load the pixels through ``read``
    with ``captured_frame=None``; when NO image anywhere in ``messages`` carries
    capture provenance, returning ``None`` preserves the exact legacy
    every-image contract. The moment any image carries ``captured_frame``
    provenance (e.g. MCP screen-capture streams), sweeping narrows to
    :func:`partition_captures`'s ``reclaimable`` set plus any excess unstamped
    ``read`` images above :data:`STALE_TOOL_READ_IMAGES_TRIGGER`: small counts
    of unstamped tool/user images and every stream's latest capture remain
    PROTECTED.
    """
    has_annotated = any(
        isinstance(block, ImageContent) and block.captured_frame is not None
        for message in messages
        for block in message.content
    )
    if not has_annotated:
        return None
    partition = partition_captures(messages)
    annotated = {
        (capture.message_index, capture.content_index) for capture in partition.reclaimable
    }
    excess_reads = _excess_tool_read_image_positions(messages)
    return frozenset(annotated | excess_reads)


def _frame_victims(
    messages: Sequence[Message],
    keep_recent_frames: int,
    *,
    reclaimable: Collection[tuple[int, int]] | None | _UnsetType = _UNSET,
) -> list[int]:
    """Indices :func:`prune_stale_frames_in_place` may blank, guards aside.

    One definition shared by the sweep and the batch-flush ceiling (through
    :func:`stale_set`), so the ceiling counts exactly what a flush would free.
    """
    resolved_reclaimable: Collection[tuple[int, int]] | None = (
        _reclaimable_frame_positions(messages)
        if isinstance(reclaimable, _UnsetType)
        else reclaimable
    )
    after, _ = prune_stale_frames(
        messages, keep_recent_frames=keep_recent_frames, reclaimable=resolved_reclaimable
    )
    victims: list[int] = []
    for index in range(len(messages)):
        if after[index] is messages[index]:
            continue
        message = messages[index]
        # User frames and markers are never candidates (see the sweep's
        # docstring); the marker check is belt-and-braces — markers are
        # user-role by construction — and keeps a future renderer that moves
        # them out of that class from letting an archive be corrupted here.
        # User-role CapturedFrames (e.g. an initial desktop kickoff frame) are
        # still classified as reclaimable by ``partition_captures`` so
        # compaction epochs and wire-budget shedding elide them safely.
        if message.role != "tool" or marker_exists([message]):
            continue
        if not _is_prunable(message) or _is_pruned(message):
            continue
        if estimate_tokens(message) < MIN_PRUNE_TOKENS:
            continue
        victims.append(index)
    return victims


@dataclass(frozen=True)
class StaleSet:
    """What a batch flush would free right now, computed ONCE per boundary.

    The ceiling (:func:`stale_flush_due`) and the frame sweep
    (:func:`prune_stale_frames_in_place`) both need the frame victims, and
    finding them copies the history and estimates every candidate; the
    session computes this once and hands it to both (agent review round 2,
    R2-m3).

    ``frames`` are stale-frame candidates (empty unless the session captured
    browser/screen views: the sweep's own gate). ``reads`` are superseded tool
    results, text or image, which every session can own. ``reclaimable_frames``
    narrows which image coordinates in ``frames`` are reclaimable when the
    history carries ``captured_frame`` provenance (``None`` in legacy
    unannotated browser mode).
    """

    frames: tuple[int, ...] = ()
    reads: tuple[int, ...] = ()
    reclaimable_frames: frozenset[tuple[int, int]] | None = None

    def indices(self) -> list[int]:
        """Every candidate once, in history order."""
        return sorted(set(self.frames) | set(self.reads))


def stale_set(
    messages: Sequence[Message],
    *,
    frames: bool = True,
    keep_recent_frames: int = SESSION_KEEP_RECENT_FRAMES,
) -> StaleSet:
    """The stale candidates in ``messages``, guards aside (see :class:`StaleSet`).

    ``frames=False`` skips the legacy browser/capture frame walk, except when
    unstamped ``read`` images have crossed :data:`STALE_TOOL_READ_IMAGES_TRIGGER`
    — in which case only those excess ``read`` image coordinates are marked
    reclaimable so distinct-path image inspection loops stay bounded even
    without browser/MCP capture. Superseded reads use the same predicate
    :func:`prune_tool_outputs` blanks by, and the same token floor.
    """
    if frames:
        reclaimable = _reclaimable_frame_positions(messages)
        frame_victims = _frame_victims(messages, keep_recent_frames, reclaimable=reclaimable)
    else:
        excess_reads = _excess_tool_read_image_positions(messages)
        if excess_reads:
            reclaimable = excess_reads
            frame_victims = _frame_victims(messages, keep_recent_frames, reclaimable=reclaimable)
        else:
            reclaimable = None
            frame_victims = []
    reads = [
        index
        for index in _superseded_indices(messages)
        if estimate_tokens(messages[index]) >= MIN_PRUNE_TOKENS
    ]
    return StaleSet(
        frames=tuple(frame_victims),
        reads=tuple(reads),
        reclaimable_frames=reclaimable,
    )


def provider_image_limit(context_window: int | None, model: Any | None = None) -> int:
    """The per-request image limit the batch flush keeps under.

    Keyed on the context window (100 on 200k-window models, 600 on >=1M
    Anthropic/Gemini/other large-window models) and OpenAI's documented
    500-image per-request cap on >=400k OpenAI routes (direct or aggregator
    ``openai/*``, e.g. ``gpt-6.2-sol``'s 872k/1.05M windows). Unknown (0/None)
    or unrecognized small windows fail closed to the small 100-image limit.
    """
    if (
        context_window
        and context_window >= STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN
        and _is_openai_model_route(model)
    ):
        return PROVIDER_IMAGE_LIMIT_OPENAI
    if context_window and context_window >= PROVIDER_IMAGE_LIMIT_LARGE_WINDOW_MIN:
        return PROVIDER_IMAGE_LIMIT_LARGE_WINDOW
    return PROVIDER_IMAGE_LIMIT_SMALL_WINDOW


def _stale_flush_diagnosis(
    messages: Sequence[Message],
    *,
    context_window: int | None = None,
    wire_bytes_trigger: int = 0,
    keep_recent_frames: int = SESSION_KEEP_RECENT_FRAMES,
    stale: StaleSet | None = None,
    max_frames: int = STALE_FLUSH_MAX_FRAMES,
    max_text_bytes: int = STALE_FLUSH_MAX_TEXT_BYTES,
    max_request_images: int = STALE_FLUSH_MAX_REQUEST_IMAGES,
    wire_trigger_share: float = STALE_FLUSH_WIRE_TRIGGER_SHARE,
    model: Any | None = None,
    cache_read_to_write_ratio: float | None = None,
    measured_conversation_tokens: int | None = None,
    protected_indices: Collection[int] = (),
) -> tuple[str | None, dict[str, int]]:
    """Return ``(reason, metrics)`` for the first crossed batch-flush ceiling."""
    if stale is None:
        stale = stale_set(messages, keep_recent_frames=keep_recent_frames)
    victim_indices = stale.indices()
    if not victim_indices:
        return None, {}
    victims = [messages[index] for index in victim_indices]
    read_indices = set(stale.reads)
    reclaimable = stale.reclaimable_frames
    stale_images = 0
    non_gui_stale_images = 0
    stale_image_counts: dict[int, int] = {}
    for index in victim_indices:
        message = messages[index]
        msg_stale_images = 0
        is_non_gui_msg = message.role == "tool" and message.tool_name in ("read", "eval")
        for position, block in enumerate(message.content):
            if not isinstance(block, ImageContent):
                continue
            if index in read_indices or reclaimable is None or (index, position) in reclaimable:
                msg_stale_images += 1
        if msg_stale_images:
            stale_images += msg_stale_images
            if is_non_gui_msg:
                non_gui_stale_images += msg_stale_images
            stale_image_counts[index] = msg_stale_images
    if stale_images >= max_frames:
        return "stale_frames", {
            "stale_frames": stale_images,
            "max_frames": max_frames,
        }
    if (
        cache_read_to_write_ratio is not None
        and math.isfinite(cache_read_to_write_ratio)
        and 0.0 < cache_read_to_write_ratio <= 1.0
    ):
        is_large_high_discount = (
            context_window is not None
            and context_window >= STALE_FLUSH_OPENAI_LARGE_WINDOW_MIN
            and cache_read_to_write_ratio
            <= STALE_FLUSH_HIGH_DISCOUNT_RATIO + _STALE_FLUSH_RATIO_EPSILON
        )
        econ_min_frames = (
            STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES
            if is_large_high_discount
            else STALE_FLUSH_ECONOMIC_MIN_FRAMES
        )
        econ_max_breakeven = (
            STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS
            if is_large_high_discount
            else STALE_FLUSH_ECONOMIC_MAX_BREAKEVEN_TURNS
        )
        has_measured_ctx = (
            isinstance(measured_conversation_tokens, int)
            and not isinstance(measured_conversation_tokens, bool)
            and measured_conversation_tokens > 0
        )
        # On large high-discount routes, allow the >=100k combined tier
        # (images + superseded reads + Pass (d) text + Pass (e) args) to
        # evaluate whenever measured context >= 100k or context is unmeasured
        # (computed from messages below), even with <12 stale images.
        can_enter_high_ctx = is_large_high_discount and (
            (
                has_measured_ctx
                and isinstance(measured_conversation_tokens, int)
                and measured_conversation_tokens >= STALE_FLUSH_HIGH_CONTEXT_MIN_TOKENS
            )
            or not has_measured_ctx
        )
        can_enter_high_image = (
            is_large_high_discount
            and non_gui_stale_images >= STALE_FLUSH_HIGH_IMAGE_MIN_STALE_IMAGES
        )
        if stale_images >= econ_min_frames or can_enter_high_ctx or can_enter_high_image:
            # A batch flush lifts the sent-prefix guard for BOTH superseded
            # reads and stale frames. Because providers without a frozen cache
            # breakpoint immediately before ``earliest_victim`` re-write the
            # entire uncached message list back to the system prefix (measured
            # live on both Anthropic and OpenAI/OpenRouter routes), charge ALL
            # surviving tokens in ``messages[0:]`` rather than only
            # ``messages[earliest_victim:]``. When
            # ``measured_conversation_tokens`` (actual wire prompt growth above
            # the static turn-1 prefix) is supplied, floor surviving rewrite
            # tokens with it so hidden server-retained thinking tokens (e.g.
            # Anthropic ``clear_thinking_20251015`` with ``keep="all"``) are
            # not ignored.
            earliest_victim = victim_indices[0]
            is_openai_route = _is_openai_model_route(model)
            victim_index_set = set(victim_indices)
            freed_image_tokens = 0
            surviving_img_tokens_by_idx: dict[int, int] = {}
            for idx, message in enumerate(messages):
                surv_tok = 0
                for position, block in enumerate(message.content):
                    if not isinstance(block, ImageContent):
                        continue
                    blk_tok = _block_image_token_estimate(block, is_openai=is_openai_route)
                    is_stale_blk = idx in victim_index_set and (
                        idx in read_indices or reclaimable is None or (idx, position) in reclaimable
                    )
                    if is_stale_blk:
                        freed_image_tokens += blk_tok
                    else:
                        surv_tok += blk_tok
                if surv_tok:
                    surviving_img_tokens_by_idx[idx] = surv_tok
            if (
                freed_image_tokens >= STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS
                or can_enter_high_ctx
                or (
                    can_enter_high_image
                    and freed_image_tokens >= STALE_FLUSH_HIGH_IMAGE_MIN_FREED_TOKENS
                )
            ):
                raw_surviving_tokens = 0
                freed_read_text_tokens = 0
                for idx in range(len(messages)):
                    msg_tokens = estimate_tokens(messages[idx])
                    total_img_here = sum(
                        1 for block in messages[idx].content if isinstance(block, ImageContent)
                    )
                    # ``estimate_tokens`` prices every image at flat
                    # ``IMAGE_TOKEN_ESTIMATE``; strip that flat charge to
                    # isolate text tokens, then re-add only surviving images at
                    # their dimension-calibrated per-block rate so OpenAI's real
                    # patch token cost neither leaves phantom freed tokens nor
                    # distorts ``wire_surviving_floor`` below.
                    text_tokens_here = max(0, msg_tokens - total_img_here * IMAGE_TOKEN_ESTIMATE)
                    if idx in read_indices:
                        # Superseded reads are completely blanked to
                        # ``SUPERSEDED_NOTICE`` (both images and text removed).
                        freed_read_text_tokens += text_tokens_here
                        continue
                    raw_surviving_tokens += text_tokens_here + surviving_img_tokens_by_idx.get(
                        idx, 0
                    )
                # Credit older text-only tool outputs (Pass d) and historical
                # assistant tool_calls arguments (Pass e) across the full
                # unfrozen slice (min_index=0) so accounting matches the full
                # messages[0:] flush rewrite (Radient Saver's frozen prefix is
                # already sliced out before this function is called).
                piggyback_freed_text_tokens = sum(
                    saved_tok
                    for _pidx, _stub, saved_tok in _piggyback_stale_text_candidates(
                        messages,
                        excluded=read_indices,
                        protected_indices=protected_indices,
                        min_index=0,
                        measure_tokens=True,
                    )
                )
                piggyback_freed_arg_tokens = sum(
                    saved_tok
                    for _pidx, _args_map, saved_tok in _piggyback_stale_tool_arg_candidates(
                        messages,
                        min_index=0,
                        measure_tokens=True,
                    )
                )
                total_piggyback_freed = piggyback_freed_text_tokens + piggyback_freed_arg_tokens
                total_freed_tokens = (
                    freed_image_tokens + freed_read_text_tokens + total_piggyback_freed
                )
                surviving_rewrite_tokens = max(0, raw_surviving_tokens - total_piggyback_freed)
                if has_measured_ctx:
                    assert isinstance(measured_conversation_tokens, int)
                    wire_surviving_floor = max(
                        0,
                        measured_conversation_tokens - total_freed_tokens,
                    )
                    surviving_rewrite_tokens = max(surviving_rewrite_tokens, wire_surviving_floor)
                    effective_ctx_tokens = measured_conversation_tokens
                else:
                    effective_ctx_tokens = (
                        raw_surviving_tokens + freed_image_tokens + freed_read_text_tokens
                    )
                is_standard_tier = (
                    stale_images >= econ_min_frames
                    and freed_image_tokens >= STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS
                )
                is_high_context_tier = (
                    is_large_high_discount
                    and effective_ctx_tokens >= STALE_FLUSH_HIGH_CONTEXT_MIN_TOKENS
                    and total_freed_tokens >= STALE_FLUSH_HIGH_CONTEXT_MIN_FREED_TOKENS
                )
                is_high_image_tier = (
                    is_large_high_discount
                    and non_gui_stale_images >= STALE_FLUSH_HIGH_IMAGE_MIN_STALE_IMAGES
                    and freed_image_tokens >= STALE_FLUSH_HIGH_IMAGE_MIN_FREED_TOKENS
                    and effective_ctx_tokens >= STALE_FLUSH_HIGH_IMAGE_MIN_CONV_TOKENS
                )
                if (
                    is_standard_tier or is_high_context_tier or is_high_image_tier
                ) and total_freed_tokens > 0:
                    write_to_read = 1.0 / cache_read_to_write_ratio
                    breakeven_turns = (
                        surviving_rewrite_tokens * write_to_read
                    ) / total_freed_tokens
                    effective_max_rewrite = STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS
                    effective_max_breakeven = econ_max_breakeven
                    if (
                        is_large_high_discount
                        and freed_image_tokens >= STALE_FLUSH_ECONOMIC_HIGH_FREED_TOKENS
                    ):
                        effective_max_rewrite = STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_REWRITE_TOKENS
                        effective_max_breakeven = max(
                            econ_max_breakeven,
                            STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_BREAKEVEN_TURNS,
                        )
                    if is_high_context_tier or is_high_image_tier:
                        effective_max_rewrite = max(
                            effective_max_rewrite,
                            STALE_FLUSH_HIGH_CONTEXT_MAX_REWRITE_TOKENS,
                        )
                        effective_max_breakeven = max(
                            effective_max_breakeven,
                            STALE_FLUSH_HIGH_CONTEXT_MAX_BREAKEVEN_TURNS,
                        )
                    if (
                        breakeven_turns <= effective_max_breakeven
                        and surviving_rewrite_tokens <= effective_max_rewrite
                    ):
                        diag_out: dict[str, int] = {
                            "stale_frames": stale_images,
                            "freed_image_tokens": freed_image_tokens,
                            "surviving_rewrite_tokens": surviving_rewrite_tokens,
                            "breakeven_turns_x100": int(round(breakeven_turns * 100)),
                            "earliest_victim": earliest_victim,
                        }
                        if piggyback_freed_text_tokens > 0:
                            diag_out["piggyback_freed_text_tokens"] = piggyback_freed_text_tokens
                        if piggyback_freed_arg_tokens > 0:
                            diag_out["piggyback_freed_arg_tokens"] = piggyback_freed_arg_tokens
                        return "stale_frames_economic", diag_out
    if stale_images:
        images = sum(
            1
            for message in messages
            for block in message.content
            if isinstance(block, ImageContent)
        )
        # Always cap caller-supplied ``max_request_images`` by the provider's
        # hard image limit minus batch headroom so no caller can exceed it.
        image_ceiling = min(
            provider_image_limit(context_window, model=model) - PROVIDER_IMAGE_LIMIT_MARGIN,
            max_request_images,
        )
        if images >= image_ceiling:
            return "request_images", {
                "request_images": images,
                "image_ceiling": image_ceiling,
                "stale_frames": stale_images,
            }
    if wire_bytes_trigger > 0:
        if reclaimable is None:
            wire_victims = victims
        else:
            wire_victims = []
            for index in victim_indices:
                message = messages[index]
                if index in read_indices:
                    wire_victims.append(message)
                else:
                    reclaimable_blocks: list[Content] = [
                        block
                        for position, block in enumerate(message.content)
                        if isinstance(block, ImageContent) and (index, position) in reclaimable
                    ]
                    if reclaimable_blocks:
                        wire_victims.append(
                            message.model_copy(update={"content": reclaimable_blocks})
                        )
        wire_bytes = estimate_wire_bytes(wire_victims)
        if wire_bytes >= wire_trigger_share * wire_bytes_trigger:
            return "wire_bytes", {
                "wire_bytes": wire_bytes,
                "wire_bytes_trigger": wire_bytes_trigger,
                "stale_frames": stale_images,
            }
    text_bytes = sum(
        len(block.text.encode("utf-8"))
        for message in victims
        for block in message.content
        if isinstance(block, TextContent)
    )
    if text_bytes >= max_text_bytes:
        return "text_bytes", {
            "text_bytes": text_bytes,
            "max_text_bytes": max_text_bytes,
        }
    return None, {}


def stale_flush_reason(
    messages: Sequence[Message],
    *,
    context_window: int | None = None,
    wire_bytes_trigger: int = 0,
    keep_recent_frames: int = SESSION_KEEP_RECENT_FRAMES,
    stale: StaleSet | None = None,
    max_frames: int = STALE_FLUSH_MAX_FRAMES,
    max_text_bytes: int = STALE_FLUSH_MAX_TEXT_BYTES,
    max_request_images: int = STALE_FLUSH_MAX_REQUEST_IMAGES,
    wire_trigger_share: float = STALE_FLUSH_WIRE_TRIGGER_SHARE,
    model: Any | None = None,
    cache_read_to_write_ratio: float | None = None,
    measured_conversation_tokens: int | None = None,
    protected_indices: Collection[int] = (),
) -> str | None:
    """Name the first batch-flush ceiling crossed, or ``None`` if below all.

    Returns one of ``"stale_frames"``, ``"stale_frames_economic"``,
    ``"request_images"``, ``"wire_bytes"``, ``"text_bytes"``, or ``None``.
    """
    reason, _metrics = _stale_flush_diagnosis(
        messages,
        context_window=context_window,
        wire_bytes_trigger=wire_bytes_trigger,
        keep_recent_frames=keep_recent_frames,
        stale=stale,
        max_frames=max_frames,
        max_text_bytes=max_text_bytes,
        max_request_images=max_request_images,
        wire_trigger_share=wire_trigger_share,
        model=model,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
        measured_conversation_tokens=measured_conversation_tokens,
        protected_indices=protected_indices,
    )
    return reason


def stale_flush_due(
    messages: Sequence[Message],
    *,
    context_window: int | None = None,
    wire_bytes_trigger: int = 0,
    keep_recent_frames: int = SESSION_KEEP_RECENT_FRAMES,
    stale: StaleSet | None = None,
    max_frames: int = STALE_FLUSH_MAX_FRAMES,
    max_text_bytes: int = STALE_FLUSH_MAX_TEXT_BYTES,
    max_request_images: int = STALE_FLUSH_MAX_REQUEST_IMAGES,
    wire_trigger_share: float = STALE_FLUSH_WIRE_TRIGGER_SHARE,
    model: Any | None = None,
    cache_read_to_write_ratio: float | None = None,
    measured_conversation_tokens: int | None = None,
    protected_indices: Collection[int] = (),
) -> bool:
    """Whether the retained stale set has crossed a batch-flush ceiling.

    The sent-prefix guard trades a prefix break per stale item for carrying
    it. That trade is only good while the carried set is small, so the
    session asks this at every tool boundary and, when it says yes, sweeps
    with ``flush=True``: everything stale goes in ONE batch, costing one break
    instead of one per item. Ceilings, first hit wins (constants above):

    (a) stale images >= ``max_frames`` (defaults to :data:`STALE_FLUSH_MAX_FRAMES`,
        reason ``"stale_frames"``);
    (b) economic breakeven (reason ``"stale_frames_economic"``): when
        ``cache_read_to_write_ratio`` is in ``(0.0, 1.0]``, stale images >=
        :data:`STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES` (on routes with
        ``context_window >= 400_000`` and ``cache_read_to_write_ratio <= 0.10``)
        or :data:`STALE_FLUSH_ECONOMIC_MIN_FRAMES` (otherwise), freed image
        tokens (using :data:`OPENAI_IMAGE_TOKEN_ESTIMATE` on OpenAI routes and
        :data:`IMAGE_TOKEN_ESTIMATE` elsewhere) >=
        :data:`STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS`, and rewriting all
        surviving uncached conversation tokens (floored by
        ``measured_conversation_tokens`` minus freed tokens when supplied)
        repays within :data:`STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS`
        (large-window high-discount) or
        :data:`STALE_FLUSH_ECONOMIC_MAX_BREAKEVEN_TURNS` (default) turns;
    (c) images in the request >= min(provider limit - margin,
        ``max_request_images``), where the provider limit is
        :func:`provider_image_limit` of ``(context_window, model)`` and
        ``max_request_images`` defaults to :data:`STALE_FLUSH_MAX_REQUEST_IMAGES`
        (reason ``"request_images"``);
    (d) stale wire bytes >= :data:`STALE_FLUSH_WIRE_TRIGGER_SHARE` of
        ``wire_bytes_trigger`` (skipped when the trigger is 0, i.e. disabled,
        reason ``"wire_bytes"``);
    (e) stale text bytes >= ``max_text_bytes`` (defaults to
        :data:`STALE_FLUSH_MAX_TEXT_BYTES`, reason ``"text_bytes"``).

    (c) counts every image, stale or not, because the provider's limit does,
    but it only fires when a flush can free an image: a request whose images
    are all recent or user-authored has nothing to batch.

    ``stale`` is the boundary's precomputed :func:`stale_set`; omitted, it is
    computed here with the frame walk on.
    """
    reason, metrics = _stale_flush_diagnosis(
        messages,
        context_window=context_window,
        wire_bytes_trigger=wire_bytes_trigger,
        keep_recent_frames=keep_recent_frames,
        stale=stale,
        max_frames=max_frames,
        max_text_bytes=max_text_bytes,
        max_request_images=max_request_images,
        wire_trigger_share=wire_trigger_share,
        model=model,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
        measured_conversation_tokens=measured_conversation_tokens,
        protected_indices=protected_indices,
    )
    if reason is not None:
        logger.debug(
            "stale flush due: reason=%s context_window=%s metrics=%s",
            reason,
            context_window,
            metrics,
        )
        return True
    return False


def _payload_of(message: Message) -> dict[str, Any]:
    """The message's provider payload when it is a plain dict, else ``{}``."""
    payload = message.provider_payload
    return payload if isinstance(payload, dict) else {}


def _details_of(message: Message) -> dict[str, Any]:
    """Structured details carried with a tool-result message.

    ``Message`` forbids extra fields, so tool metadata rides in
    ``provider_payload`` (set by the loop when it converts a ``ToolResult``):
    ``details = provider_payload.get('details')`` — e.g. ``{'path': ...}``
    for read/glob/grep results.
    """
    details = _payload_of(message).get("details")
    return details if isinstance(details, dict) else {}


def _is_useless(message: Message) -> bool:
    """Whether the tool flagged this result contextually worthless.

    The flag lands at ``provider_payload['useless']`` (details as a lenient
    fallback). Errors are never useless (errors win) — enforced here even
    though tools must not set both.
    """
    if message.is_error:
        return False
    payload = _payload_of(message)
    if payload.get("useless"):
        return True
    details = payload.get("details")
    return isinstance(details, dict) and bool(details.get("useless"))


def _is_pruned(message: Message) -> bool:
    """Whether a prior prune pass already blanked this result."""
    return bool(_payload_of(message).get("pruned")) or bool(_details_of(message).get("pruned"))


def _is_prunable(message: Message) -> bool:
    """One gate for BOTH prune passes (``protectedTools`` applies to the
    superseded AND useless passes alike): never errors, never skill/guide reads.

    Skill and guide reads are exempt because a pruned one gets re-read in a
    loop — guides carry MUST-read rules whose loss is the same failure as a
    lost skill, and Fix A now stamps ``guide://`` on filesystem guide reads
    too, so exempting only ``skill://`` would leave exactly those new shaped
    results blankable. Protection matches ``["skill", isSkillReadToolResult]``:
    the ``skill`` tool itself, or a ``read`` result whose recorded target is a
    ``skill://``/``guide://`` URL — the loop stores internal-URL reads under
    ``details['url']`` (tools/builtin.py) and filesystem reads under
    ``details['path']``; both are checked.
    """
    if message.is_error:
        return False
    if message.tool_name == "skill":
        return False
    if message.tool_name == "read":
        details = _details_of(message)
        for key in ("path", "url"):
            value = details.get(key)
            if isinstance(value, str) and value.startswith(("skill://", "guide://")):
                return False
    return True


def _supersede_key(message: Message) -> str | None:
    """Group key for supersede detection.

    ``(tool_name, details['path'], details['range'])`` when a path is present:
    a later result for the same tool reading the same file supersedes the
    earlier one. Results without a path are exempt — grouping them by bare
    tool name would blank legitimately distinct outputs (two different bash
    runs, two searches). Mirrors the established behavior, where only path-carrying read results
    supersede.

    The range rides in the key: a ranged read must NOT supersede a different
    range of the same file (they share not one line), while a full-file read
    supersedes every earlier range — handled in the pass below.

    ``details['supersede_key']`` lets a tool opt a result in explicitly, for
    resources a path does not name: a URL, a page, a live surface. It is an
    OPT-IN the emitting tool states, deliberately not inferred from ambient
    fields like a url or a surface handle. Inference is unsafe here because a
    single handle covers many DIFFERENT results: the browser tool stamps its
    ``surface_id`` on every action, so keying on it made a 40-character
    ``click`` blank the accessibility snapshot and console errors the agent had
    just gathered to decide what to click. Only the tool knows which of its
    results are re-reads of one thing and which are distinct observations of
    it, so only the tool may say so.

    The value must therefore identify the CONTENT, including any variant that
    changes what comes back (a raw versus rendered fetch of one URL is two
    different answers, not one superseding the other).
    """
    details = _details_of(message)
    if not message.tool_name:
        return None
    path = details.get("path")
    if isinstance(path, str) and path:
        # The namespace marker prevents a path crafted like a declared key
        # from colliding with a tool's explicit opt-in contract.
        return f"{message.tool_name}:path:{path}:{details.get('range') or 'full'}"
    declared = details.get("supersede_key")
    if isinstance(declared, str) and declared:
        return f"{message.tool_name}:declared:{declared}"
    return None


def _supersede_path_range(message: Message) -> tuple[str, str | None] | None:
    """(path, range-or-None) for the supersede pass."""
    details = _details_of(message)
    path = details.get("path")
    if isinstance(path, str) and path and message.tool_name:
        return path, details.get("range")
    return None


def _span_of(
    path_range: tuple[str, str | None],
) -> tuple[str, tuple[int, int]] | None:
    """``(path, (start, end))`` for a ranged read, or None for full/non-file.

    ``range`` is a 1-based inclusive ``"start-end"`` (or ``"start-"``). A
    ``None`` or ``"full"`` range is a full read (handled by the full-path
    supersede, not here). Any unparsable range degrades to None: an
    unreadable spec must not blank a real read on a guess.
    """
    path, spec = path_range
    if not spec or spec == "full":
        return None
    try:
        start_s, sep, end_s = spec.partition("-")
        start = int(start_s)
        if not sep:
            return None
        end = int(end_s) if end_s.strip() else None
    except (TypeError, ValueError):
        return None
    if start < 1 or (end is not None and end < start):
        return None
    return path, (start, end if end is not None else start)


def _blank(message: Message, notice: str) -> None:
    """Replace ``message`` content with ``notice`` and mark it pruned.

    Pairing survives (the message object stays at its index with its
    ``tool_call_id``). The prior payload is preserved and gains the marker:
    ``provider_payload = {**old_payload, 'pruned': True}`` — the pruned flag
    must not mask any previously stored keys. The estimate cache is
    invalidated because the content changed in place.
    """
    old_payload = _payload_of(message)
    message.content = [TextContent(text=notice)]
    message.provider_payload = {**old_payload, "pruned": True}
    invalidate_message_cache(message)


def _superseded_indices(messages: Sequence[Message]) -> list[int]:
    """Indices of tool results a newer result for the same resource supersedes.

    Newest first. One definition shared by :func:`prune_tool_outputs` and the
    batch-flush ceiling (:func:`stale_set`), so the ceiling counts exactly
    what the prune would blank. Pure: reads ``messages``, mutates nothing.
    """
    # Walk newest-to-oldest; a seen key marks any
    # earlier result with the same key superseded, and a seen FULL read marks
    # any earlier RANGED read of the same path superseded (never the reverse).
    # A seen ranged read ALSO supersedes an earlier ranged read of the same
    # path whose span it fully covers — the model pages through a large file
    # in overlapping chunks (read 162-500, then 540-900, ...), and without
    # coverage supersede every chunk stays live, burning the whole file into
    # context N times. Coverage, not mere adjacency: a later read only blanks
    # an earlier one it genuinely includes.
    seen_keys: set[str] = set()
    seen_full_paths: set[str] = set()
    seen_covered_spans: dict[str, list[tuple[int, int]]] = {}
    superseded: list[int] = []
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message.role != "tool":
            continue
        if not _is_prunable(message):
            continue
        if _is_pruned(message):
            continue
        key = _supersede_key(message)
        if key is None:
            continue
        path_range = _supersede_path_range(message)
        span = _span_of(path_range) if path_range is not None else None
        is_superseded = key in seen_keys or (
            path_range is not None
            and path_range[1] is not None
            and path_range[0] in seen_full_paths
        )
        if not is_superseded and span is not None:
            path, (start, end) = span
            for later_start, later_end in seen_covered_spans.get(path, []):
                if start >= later_start and end <= later_end:
                    is_superseded = True
                    break
        if is_superseded:
            superseded.append(i)
        seen_keys.add(key)
        if path_range is not None and path_range[1] is None:
            seen_full_paths.add(path_range[0])
        elif span is not None:
            path, (start, end) = span
            seen_covered_spans.setdefault(path, []).append((start, end))
    return superseded


def _is_invalid_arguments_error(message: Message) -> bool:
    """Whether ``message`` is an unpruned ``invalid_arguments`` tool error."""
    if message.role != "tool" or not message.is_error or _is_pruned(message):
        return False
    if not message.tool_name:
        return False
    payload = _payload_of(message)
    # Never blank privacy/secret refusals that anchor host recovery reminders
    # to signed thinking on replay (see ``harness.replay_bound``).
    if payload.get(MEMORY_RECOVERY_KEY) is True:
        return False
    if payload.get("fault_kind") == FAULT_INVALID_ARGUMENTS:
        return True
    details = _details_of(message)
    return (
        details.get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
        or details.get("fault") == FAULT_INVALID_ARGUMENTS
    )


def _superseded_invalid_arg_error_indices(messages: Sequence[Message]) -> list[int]:
    """Return indices of ``invalid_arguments`` errors immediately resolved on retry.

    An index ``i`` qualifies ONLY when ``messages[i]`` is an unpruned
    ``invalid_arguments`` tool error AND the immediately following
    assistant+tool exchange calls the exact same ``tool_name`` with
    ``is_error is False`` (proving the model already consumed the schema error,
    fixed its arguments, and succeeded). Sibling calls in the same tool batch
    never qualify because the model has not yet observed ``messages[i]``.
    Callers still apply the cache-safe sent-prefix guard (``idle`` or
    ``i >= sent_end``) and ``MIN_PRUNE_TOKENS``.
    """
    n = len(messages)
    resolved: list[int] = []
    for i, message in enumerate(messages):
        if not _is_invalid_arguments_error(message):
            continue
        target_tool = message.tool_name
        # Skip remaining tool results from the same assistant batch; never
        # blank an unseen error because a parallel sibling succeeded, and never
        # blank any refusal belonging to a memory-write recovery group (the
        # loop stamps ``MEMORY_RECOVERY_KEY`` on the last result of the batch).
        j = i + 1
        batch_has_memory_recovery = False
        while j < n and messages[j].role == "tool":
            if _payload_of(messages[j]).get(MEMORY_RECOVERY_KEY) is True:
                batch_has_memory_recovery = True
            j += 1
        if batch_has_memory_recovery:
            continue
        if j >= n or messages[j].role != "assistant":
            continue
        # Inspect the contiguous tool results of that immediate next assistant turn.
        k = j + 1
        retry_succeeded = False
        while k < n and messages[k].role == "tool":
            nxt = messages[k]
            if nxt.tool_name == target_tool and not nxt.is_error:
                retry_succeeded = True
                break
            k += 1
        if retry_succeeded:
            resolved.append(i)
    return resolved


def _piggyback_stale_text_candidates(
    messages: Sequence[Message],
    *,
    excluded: Collection[int] = (),
    protected_indices: Collection[int] = (),
    min_index: int = 0,
    measure_tokens: bool = False,
) -> list[tuple[int, str, int]]:
    # Identify older (>=10 assistant turns, >=1.5 KiB; or >=20 assistant turns,
    # >=512 chars for eval/bash) text-only tool outputs at idx >= min_index
    # eligible for compact head/tail elision during an ALREADY-TRIGGERED
    # flush=True rewrite. Pure: reads messages, mutates nothing.
    n = len(messages)
    if n == 0:
        return []
    excluded_set = set(excluded)
    protected_set = set(protected_indices)
    assistant_turns_after = [0] * n
    seen_assistants = 0
    for idx in range(n - 1, -1, -1):
        assistant_turns_after[idx] = seen_assistants
        if messages[idx].role == "assistant":
            seen_assistants += 1

    candidates: list[tuple[int, str, int]] = []
    for idx, msg in enumerate(messages):
        if idx < min_index or idx in excluded_set or idx in protected_set:
            continue
        turns_after = assistant_turns_after[idx]
        if turns_after < PIGGYBACK_STALE_TEXT_KEEP_RECENT_TURNS:
            continue
        if msg.role != "tool" or not _is_prunable(msg) or _is_pruned(msg):
            continue
        if msg.tool_name in _PIGGYBACK_PROTECTED_TOOLS:
            continue
        if marker_exists([msg]):
            continue
        if not msg.content or any(not isinstance(block, TextContent) for block in msg.content):
            continue
        if _payload_of(msg).get(MEMORY_RECOVERY_KEY):
            continue
        details = _details_of(msg)
        if any(
            isinstance(details.get(k), str) and str(details.get(k)).startswith("memory://")
            for k in ("path", "url")
        ):
            continue
        original_text = "\n".join(
            block.text for block in msg.content if isinstance(block, TextContent) and block.text
        )
        if len(original_text) >= PIGGYBACK_STALE_TEXT_MIN_CHARS:
            edge = PIGGYBACK_STALE_TEXT_STUB_EDGE_CHARS
            min_saved = PIGGYBACK_STALE_TEXT_MIN_SAVED_CHARS
        elif (
            turns_after >= PIGGYBACK_STALE_TEXT_DEEP_KEEP_RECENT_TURNS
            and msg.tool_name in _PIGGYBACK_DEEP_ELIGIBLE_TOOLS
            and len(original_text) >= PIGGYBACK_STALE_TEXT_DEEP_MIN_CHARS
        ):
            edge = PIGGYBACK_STALE_TEXT_DEEP_STUB_EDGE_CHARS
            min_saved = PIGGYBACK_STALE_TEXT_DEEP_MIN_SAVED_CHARS
        else:
            continue

        spills: list[str] = []
        for match in _PIGGYBACK_SPILL_HANDLE_RE.finditer(original_text):
            handle = match.group(0).rstrip(".,;:")
            if handle and handle not in spills:
                spills.append(handle)
                if len(spills) >= 3:
                    break
        meta_parts: list[str] = []
        if msg.tool_name in ("read", "read_file"):
            raw_path = details.get("path")
            if isinstance(raw_path, str) and raw_path:
                raw_range = details.get("range")
                if isinstance(raw_range, str) and raw_range and raw_range != "full":
                    meta_parts.append(f"path={raw_path} range={raw_range}")
                else:
                    meta_parts.append(f"path={raw_path}")
        if spills:
            meta_parts.append(f"spills={', '.join(spills)}")
        meta_suffix = f"; {'; '.join(meta_parts)}" if meta_parts else ""
        head = original_text[:edge].rstrip()
        tail = original_text[-edge:].lstrip()
        omitted = max(0, len(original_text) - len(head) - len(tail))
        header = (
            f"[{msg.tool_name or 'tool'} output elided during flush: "
            f"omitted {omitted:,} chars{meta_suffix}]"
        )
        stub = f"{header}\n{head}\n[...]\n{tail}"
        saved_chars = len(original_text) - len(stub)
        if saved_chars < min_saved:
            continue
        if measure_tokens:
            orig_tok = estimate_tokens(msg)
            stub_msg = Message(
                role="tool",
                tool_call_id=msg.tool_call_id,
                tool_name=msg.tool_name,
                content=[TextContent(text=stub)],
            )
            saved_tokens = max(0, orig_tok - estimate_tokens(stub_msg))
        else:
            saved_tokens = saved_chars // 4
        candidates.append((idx, stub, saved_tokens))
    return candidates


def _compact_tool_call_arguments(call: ToolCall) -> dict[str, Any] | None:
    # Build a wire-safe, schema-imitation-safe compacted arguments dict for a
    # verbose historical tool call (batch `actions` arrays or long `eval` code).
    args = call.arguments
    if not isinstance(args, dict):
        return None
    actions = args.get("actions")
    if isinstance(actions, list):
        orig_str = (
            call.raw_arguments
            if isinstance(call.raw_arguments, str) and call.raw_arguments
            else json.dumps(args, sort_keys=True)
        )
        if len(orig_str) < PIGGYBACK_STALE_ACTION_ARGS_MIN_CHARS:
            return None
        counts: Counter[str] = Counter()
        wait_s = 0.0
        for act in actions:
            if isinstance(act, dict):
                act_type = str(act.get("type") or act.get("kind") or "action").strip() or "action"
                counts[act_type] += 1
                if act_type.lower() == "wait":
                    secs = act.get("seconds")
                    if (
                        isinstance(secs, (int, float))
                        and not isinstance(secs, bool)
                        and math.isfinite(secs)
                        and secs > 0.0
                    ):
                        wait_s += float(secs)
            else:
                counts["action"] += 1
        top_parts = [f"{kind}x{cnt}" for kind, cnt in counts.most_common(5)]
        if len(counts) > 5:
            top_parts.append(f"+{len(counts) - 5} types")
        hist = ", ".join(top_parts) if top_parts else "empty"
        wait_note = f" ({wait_s:.1f}s wait)" if wait_s > 0.0 else ""
        compacted: dict[str, Any] = {
            "_elided": (
                f"[{len(actions)} actions elided during flush: "
                f"{hist}{wait_note}; {len(orig_str):,} chars omitted]"
            )
        }
        compacted_str = json.dumps(compacted, sort_keys=True)
        if len(orig_str) - len(compacted_str) < PIGGYBACK_STALE_ACTION_ARGS_MIN_SAVED_CHARS:
            return None
        return compacted

    if call.name == "eval" and isinstance(args.get("code"), str):
        code = args["code"]
        if len(code) < PIGGYBACK_STALE_EVAL_CODE_MIN_CHARS:
            return None
        orig_str = (
            call.raw_arguments
            if isinstance(call.raw_arguments, str) and call.raw_arguments
            else json.dumps(args, sort_keys=True)
        )
        compacted_eval: dict[str, Any] = {
            "_elided": f"[eval code elided during flush: {len(code):,} chars omitted]"
        }
        compacted_str = json.dumps(compacted_eval, sort_keys=True)
        if len(orig_str) - len(compacted_str) < PIGGYBACK_STALE_EVAL_CODE_MIN_SAVED_CHARS:
            return None
        return compacted_eval

    return None


def _piggyback_stale_tool_arg_candidates(
    messages: Sequence[Message],
    *,
    min_index: int = 0,
    measure_tokens: bool = False,
) -> list[tuple[int, dict[str, dict[str, Any]], int]]:
    # Identify historical (>=15 assistant turns behind, idx >= min_index)
    # assistant tool_calls whose verbose arguments can be compacted during an
    # ALREADY-TRIGGERED flush=True rewrite. Pure: reads messages, mutates nothing.
    n = len(messages)
    if n == 0:
        return []
    assistant_turns_after = [0] * n
    seen_assistants = 0
    for idx in range(n - 1, -1, -1):
        assistant_turns_after[idx] = seen_assistants
        if messages[idx].role == "assistant":
            seen_assistants += 1

    candidates: list[tuple[int, dict[str, dict[str, Any]], int]] = []
    for idx, msg in enumerate(messages):
        if idx < min_index:
            continue
        if assistant_turns_after[idx] < PIGGYBACK_STALE_ARGS_KEEP_RECENT_TURNS:
            continue
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        if _payload_of(msg).get("tool_args_pruned"):
            continue
        if marker_exists([msg]):
            continue
        call_args_map: dict[str, dict[str, Any]] = {}
        saved_chars = 0
        for call in msg.tool_calls:
            if not call.id:
                continue
            compacted = _compact_tool_call_arguments(call)
            if compacted is None:
                continue
            orig_str = (
                call.raw_arguments
                if isinstance(call.raw_arguments, str) and call.raw_arguments
                else json.dumps(call.arguments, sort_keys=True)
            )
            saved_chars += max(0, len(orig_str) - len(json.dumps(compacted, sort_keys=True)))
            call_args_map[call.id] = compacted
        if not call_args_map:
            continue
        if measure_tokens:
            # Construct fresh Messages (new ids so estimate_tokens never hits
            # _ESTIMATE_CACHE[msg.id]) carrying only the affected calls so
            # content cancels out cleanly.
            orig_calls = [c for c in msg.tool_calls if c.id in call_args_map]
            new_calls = [
                c.model_copy(update={"arguments": dict(call_args_map[c.id]), "raw_arguments": None})
                for c in orig_calls
            ]
            orig_tok = estimate_tokens(Message(role="assistant", content=[], tool_calls=orig_calls))
            new_tok = estimate_tokens(Message(role="assistant", content=[], tool_calls=new_calls))
            saved_tokens = max(0, orig_tok - new_tok)
        else:
            saved_tokens = saved_chars // 4
        candidates.append((idx, call_args_map, saved_tokens))
    return candidates


def _blank_tool_call_arguments(
    message: Message,
    call_args_map: Mapping[str, dict[str, Any]],
) -> None:
    # Compact historical assistant tool_calls arguments in place during flush=True.
    # Always clears raw_arguments=None so wire serializers and token estimators
    # use the compacted arguments dict, and stamps tool_args_pruned=True (never
    # pruned=True, which would overwrite assistant prose during journaling).
    if not message.tool_calls or not call_args_map:
        return
    message.tool_calls = [
        (
            call.model_copy(
                update={"arguments": dict(call_args_map[call.id]), "raw_arguments": None}
            )
            if call.id in call_args_map
            else call
        )
        for call in message.tool_calls
    ]
    message.provider_payload = {
        **_payload_of(message),
        "tool_args_pruned": True,
    }
    invalidate_message_cache(message)


def prune_tool_outputs(
    messages: Sequence[Message],
    now_ms: int,
    last_activity_ms: int,
    idle_flush_ms: int = IDLE_FLUSH_MS,
    *,
    flush: bool = False,
    cache_read_to_write_ratio: float | None = None,
    protected_indices: Collection[int] = (),
    piggyback_min_index: int = 0,
) -> tuple[list[Message], bool]:
    """Blank superseded and useless tool outputs in place.

    ``now_ms`` and ``last_activity_ms`` are MILLISECONDS epoch values — the
    idle-flush gap is compared against ``idle_flush_ms`` directly, so passing
    seconds here silently disables the idle flush (see RC-8 regression test).

    Returns ``(messages, changed)`` — the same messages, mutated in place;
    ``changed`` is True when at least one result was blanked. Messages are
    NEVER removed so tool-call/result pairing survives for every provider.

    Guards, in order per candidate: never errors, never skill/guide reads,
    never already-pruned, never below :data:`MIN_PRUNE_TOKENS`, and never in
    the already-SENT prefix (:func:`_sent_prefix_end`) — unless the idle flush
    window has elapsed, or (superseded pass only) the victim is at least as
    large as the suffix it invalidates and at least
    :data:`OVERSIZED_SUPERSEDE_TOKENS`.

    ``flush=True`` lifts the sent-prefix guard for this call: the caller has
    decided a batch flush is due (see :func:`stale_flush_due`), and riding the
    same break releases the superseded reads that piled up beside the frames.
    """
    if not messages:
        return list(messages), False

    idle = flush or (now_ms - last_activity_ms) >= idle_flush_ms

    # Pass (a): superseded reads (see :func:`_superseded_indices`).
    superseded = _superseded_indices(messages)

    # Pass (b): useless-flagged results (excluding supersede victims).
    superseded_set = set(superseded)
    useless = [
        i
        for i, message in enumerate(messages)
        if message.role == "tool"
        and i not in superseded_set
        and _is_prunable(message)
        and not _is_pruned(message)
        and _is_useless(message)
    ]

    # Pass (c): immediately-retried invalid_arguments errors (strictly cache-safe:
    # only blanked on idle/flush or unsent tail ``i >= sent_end``, never breaking
    # a live warm prefix).
    excluded = superseded_set | set(useless)
    invalid_arg_errors = [
        i for i in _superseded_invalid_arg_error_indices(messages) if i not in excluded
    ]

    # Suffix sums are computed HERE, after the candidate passes, and only when
    # there is a candidate to judge. They are read by exactly one guard below
    # (the oversized-supersede exception), and all passes above
    # are pure structural walks that never look at a token count — so deferring
    # is behaviour-identical: nothing has been mutated yet, and the sums are a
    # pure function of ``messages``.
    #
    # It matters because the estimator is not cheap to reach. The first
    # ``estimate_tokens`` call in a process loads tiktoken's cl100k_base BPE
    # table, which costs ~84 ms and ~43.6 MB RSS (measured with
    # scripts/bench_base_overhead.py) — 43% of the peak RSS of a no-op ``exec``
    # run. Pruning runs every turn, while the common turn has NO prunable tool
    # output at all (and a no-op run has no tool results whatsoever), so the
    # old unconditional call made every session pay 43.6 MB to decide there was
    # nothing to prune. Candidates present -> the guard needs real numbers and
    # we pay honestly.
    suffix_tokens = compute_suffix_tokens(messages) if (superseded or useless) else []
    sent_end = _sent_prefix_end(messages)

    high_discount_ratio: float | None = (
        cache_read_to_write_ratio
        if (
            cache_read_to_write_ratio is not None
            and math.isfinite(cache_read_to_write_ratio)
            and 0.0
            < cache_read_to_write_ratio
            <= STALE_FLUSH_HIGH_DISCOUNT_RATIO + _STALE_FLUSH_RATIO_EPSILON
        )
        else None
    )

    changed = False
    # WHY the three passes do not share the oversized exception (R2): the
    # exception's arithmetic is supersede-specific — a superseded victim is
    # dead weight that would otherwise be re-billed verbatim on every
    # request, so a victim outweighing its suffix repays the one re-write
    # immediately. A useless-flagged result or resolved invalid-arguments error
    # buys no such warm-prefix break repayment, so both keep the plain guard.
    for indices, notice, is_superseded_pass in (
        (superseded, SUPERSEDED_NOTICE, True),
        (useless, USELESS_NOTICE, False),
        (invalid_arg_errors, INVALID_ARGUMENTS_NOTICE, False),
    ):
        for i in indices:
            message = messages[i]
            victim_tokens = estimate_tokens(message)
            if victim_tokens < MIN_PRUNE_TOKENS:
                continue
            if not idle and i < sent_end:
                # Already sent, so a live cache entry may cover it: blanking it
                # invalidates every entry written since (see the module
                # docstring for the measured collapse). Leave it for the idle
                # flush or for compaction, which rebuilds the cache anyway — UNLESS this
                # is a superseded victim that alone outweighs the rewrite cost
                # (see OVERSIZED_SUPERSEDE_TOKENS /
                # OVERSIZED_SUPERSEDE_HIGH_DISCOUNT_MIN_TOKENS). On high-discount
                # routes (ratio <= 0.10, i.e. 10x-25x write/read), breaking a warm
                # prefix mid-turn requires a much larger victim so the rewrite
                # premium is genuinely repaid.
                if is_superseded_pass:
                    if high_discount_ratio is not None:
                        min_victim = max(
                            OVERSIZED_SUPERSEDE_HIGH_DISCOUNT_MIN_TOKENS,
                            int(suffix_tokens[i] * 0.5 / high_discount_ratio),
                        )
                        oversized_supersede = victim_tokens >= min_victim
                    else:
                        oversized_supersede = (
                            victim_tokens >= OVERSIZED_SUPERSEDE_TOKENS
                            and victim_tokens >= suffix_tokens[i]
                        )
                else:
                    oversized_supersede = False
                if not oversized_supersede:
                    continue
            _blank(message, notice)
            changed = True

    # Pass (d) & Pass (e): piggyback stale-text elision and historical assistant
    # tool_calls argument compaction ONLY when a batch flush has already decided
    # to rewrite the prefix (flush=True), strictly at idx >= piggyback_min_index
    # so the pre-victim warm prefix stays 100% byte-identical.
    if flush:
        piggyback = _piggyback_stale_text_candidates(
            messages,
            excluded=superseded_set | set(useless) | set(invalid_arg_errors),
            protected_indices=protected_indices,
            min_index=piggyback_min_index,
        )
        for idx, stub, _saved_tok in piggyback:
            _blank(messages[idx], stub)
            changed = True
        for idx, call_args_map, _saved_tok in _piggyback_stale_tool_arg_candidates(
            messages,
            min_index=piggyback_min_index,
        ):
            _blank_tool_call_arguments(messages[idx], call_args_map)
            changed = True

    return list(messages), changed


_GUI_CAPTURE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "desktop_actions",
        "desktop_screenshot",
        "desktop_inspect_region",
        "screenshot",
        "computer",
        "computer_use",
        "episode_actions_apply_actions",
    }
)
_GUI_CAPTURE_SCOPE_PREFIXES: tuple[str, ...] = (
    "mcp:desktop",
    "desktop:",
    "computer:",
    "screen:",
)
_GUI_CAPTURE_MCP_SERVERS: frozenset[str] = frozenset(
    {
        "desktop",
        "computer",
        "screen",
        "episode-actions",
        "episode_actions",
    }
)
_GUI_CAPTURE_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "desktop_actions",
        "desktop_screenshot",
        "desktop_inspect_region",
        "screenshot",
        "computer",
        "computer_use",
        "apply_actions",
    }
)
_NON_GUI_PRESERVE_TEXT_TOOLS: frozenset[str] = frozenset({"eval", "read", "read_file"})
_NON_GUI_PRESERVE_TEXT_SCOPES: frozenset[str] = frozenset({"builtin:eval", "builtin:read"})


def _is_gui_capture_tool_name(tool_name: str) -> bool:
    """Return True when ``tool_name`` names a desktop/GUI screen-capture tool."""
    base = re.sub(r"_\d+$", "", tool_name.strip().lower())
    if not base:
        return False
    if base in _GUI_CAPTURE_TOOL_NAMES:
        return True
    return any(base.endswith(f"_{suffix}") for suffix in _GUI_CAPTURE_TOOL_NAMES)


def _is_gui_capture_producer_scope(producer_scope: str) -> bool:
    """Return True when ``producer_scope`` identifies a desktop/GUI capture stream.

    Matches both short scopes (``mcp:desktop``, ``desktop:...``, ``computer:...``,
    ``screen:...``) and the live MCP bridge format stamped by
    ``tool_bridge.capture_producer_scope`` (``mcp:<session_id>:<server>:<tool>``
    for ``desktop_mcp.py`` and ``action_server.py``).
    """
    low = producer_scope.strip().lower()
    if not low or low in _NON_GUI_PRESERVE_TEXT_SCOPES or low.startswith("builtin:"):
        return False
    if low in ("mcp:desktop", "desktop", "computer", "screen") or low.startswith(
        _GUI_CAPTURE_SCOPE_PREFIXES
    ):
        return True
    parts = low.split(":")
    if len(parts) >= 4 and parts[0] == "mcp":
        server_part = parts[-2]
        tool_part = parts[-1]
        if server_part in _GUI_CAPTURE_MCP_SERVERS and (
            tool_part in _GUI_CAPTURE_MCP_TOOLS or tool_part.endswith("_screenshot")
        ):
            return True
        if tool_part in (
            "desktop_actions",
            "desktop_screenshot",
            "desktop_inspect_region",
            "computer_use",
        ):
            return True
    return False


def _is_captured_stream_frame_message(
    message: Message,
    *,
    positions: Collection[int] | None = None,
) -> bool:
    """True when ``message`` is a non-error desktop/GUI capture stream frame.

    Desktop/GUI capture tools (``mcp__desktop_actions``,
    ``mcp__desktop_inspect_region``, ``mcp__episode_actions_apply_actions``,
    etc.) emit repetitive boilerplate geometry/sha256 text on every screenshot
    frame; once the frame is superseded, collapsing that boilerplate to
    :data:`STALE_FRAME_NOTICE` shrinks each pruned frame from ~78 to ~15 tokens.

    Non-GUI tools that attach ``captured_frame`` alongside substantive text —
    specifically ``eval`` (``show_image`` with ``print(...)`` stdout),
    ``read``/``read_file`` (file-path captions and contact sheets), and generic
    non-GUI MCP tools — return ``False`` so their text is ALWAYS preserved.
    """
    if message.role != "tool" or message.is_error:
        return False
    tool_name = (message.tool_name or "").strip().lower()
    if tool_name in _NON_GUI_PRESERVE_TEXT_TOOLS:
        return False
    tool_is_gui = _is_gui_capture_tool_name(tool_name)
    saw_image = False
    for pos, block in enumerate(message.content):
        if positions is not None and pos not in positions:
            continue
        if isinstance(block, ImageContent):
            saw_image = True
            frame = block.captured_frame
            if frame is None:
                return False
            scope_low = frame.producer_scope.strip().lower()
            if scope_low in _NON_GUI_PRESERVE_TEXT_SCOPES or scope_low.startswith("builtin:"):
                return False
            if not (tool_is_gui or _is_gui_capture_producer_scope(scope_low)):
                return False
    return saw_image


def _blank_frames(
    message: Message,
    *,
    index: int = 0,
    reclaimable: Collection[tuple[int, int]] | None = None,
) -> int:
    """Fold ``message``'s reclaimable image blocks into :data:`STALE_FRAME_NOTICE`.

    In place, like :func:`prune_tool_outputs` blanks tool outputs — the session
    owns its messages, and its prune journal persists the blanking by the
    ``pruned`` marker afterwards. Text survives for ``read`` / unstamped image
    frames (a frame's caption names the file it came from, so the model can
    re-read pixels that are gone), whereas superseded GUI capture stream frames
    collapse directly to :data:`STALE_FRAME_NOTICE` to avoid retaining redundant
    per-frame geometry/hash boilerplate. When every image in ``message`` is
    reclaimable (the universal single-frame and legacy browser cases), the whole
    content collapses to a single text block because the journal replays
    ``message.text`` as one block (``append_prune`` → ``_pruned_entry``);
    keeping the original text blocks and appending a notice would make a resumed
    context differ in block structure from the live one.

    When ``reclaimable`` is given and ``message`` ALSO contains protected image
    blocks (unstamped images or a stream's latest capture), ONLY the reclaimable
    image blocks are replaced via :func:`_without_frames`, protected images stay
    untouched, and ``pruned: True`` is NOT stamped (a text-only prune journal
    row would drop surviving protected images on resume, and keeping it unmarked
    lets a surviving latest-stream capture become reclaimable once superseded).
    Returns the number of image blocks replaced.
    """
    if reclaimable is None:
        dropped = sum(1 for block in message.content if isinstance(block, ImageContent))
        if dropped == 0:
            return 0
        if _is_captured_stream_frame_message(message):
            folded = STALE_FRAME_NOTICE
        else:
            text = "".join(
                block.text for block in message.content if isinstance(block, TextContent)
            ).strip()
            folded = f"{text}\n{STALE_FRAME_NOTICE}" if text else STALE_FRAME_NOTICE
        message.content = [TextContent(text=folded)]
        message.provider_payload = {**_payload_of(message), "pruned": True}
        invalidate_message_cache(message)
        return dropped

    dropped = 0
    protected_images = 0
    for position, block in enumerate(message.content):
        if isinstance(block, ImageContent):
            if (index, position) in reclaimable:
                dropped += 1
            else:
                protected_images += 1
    if dropped == 0:
        return 0
    if protected_images == 0:
        if _is_captured_stream_frame_message(message):
            folded = STALE_FRAME_NOTICE
        else:
            text = "".join(
                block.text for block in message.content if isinstance(block, TextContent)
            ).strip()
            folded = f"{text}\n{STALE_FRAME_NOTICE}" if text else STALE_FRAME_NOTICE
        message.content = [TextContent(text=folded)]
        message.provider_payload = {**_payload_of(message), "pruned": True}
        invalidate_message_cache(message)
        return dropped

    message.content = _without_frames(message.content, index=index, reclaimable=reclaimable)
    invalidate_message_cache(message)
    return dropped


def prune_stale_frames_in_place(
    messages: Sequence[Message],
    *,
    now_ms: int,
    last_activity_ms: int,
    keep_recent_frames: int = SESSION_KEEP_RECENT_FRAMES,
    idle_flush_ms: int = IDLE_FLUSH_MS,
    flush: bool = False,
    victims: Sequence[int] | None = None,
    reclaimable: Collection[tuple[int, int]] | None | _UnsetType = _UNSET,
) -> int:
    """Blank stale frames in place — the session-side sibling of
    :func:`prune_stale_frames`.

    Reuses that function's retention rule — everything outside the newest
    ``keep_recent_frames`` frame-bearing messages is superseded by a newer
    view — and applies the same caller guards :func:`prune_tool_outputs`
    applies, so the session's two in-place sweeps behave alike:

    - never errors and never skill/guide reads (:func:`_is_prunable`), never an
      already-pruned result, and never below :data:`MIN_PRUNE_TOKENS`;
    - never a candidate the provider has already been sent
      (:func:`_sent_prefix_end`) — mutating there invalidates every cache
      entry written since, which on a frame-dense run collapses the read to
      the system head (see the module docstring) — *unless* the idle flush
      (``idle_flush_ms`` since the last provider request) proves the cache
      cold, or the caller passes ``flush=True`` because a batch-flush ceiling
      was crossed (:func:`stale_flush_due`). By the time a newer frame
      supersedes one, it has usually been sent, so frames leave in batches:
      at an idle flush, at a batch flush, or by compaction.

    When ``messages`` carries ``captured_frame`` provenance on any image (e.g.
    MCP screen captures), victim selection and blanking narrow automatically to
    :func:`partition_captures`'s ``reclaimable`` set so unstamped images (such
    as ``read`` on a PNG) and each stream's latest capture remain protected.
    Legacy unannotated browser histories keep the exact pre-existing contract.

    Two deliberate narrowings vs the runner's primitive, each the reason this
    sibling exists. Only TOOL-result frames are candidates: the runner's
    history has no user-authored frames, while a session does, and blanking a
    frame a human pasted would be a visible loss of the user's own message —
    markers are not candidates either (user-role by construction; their
    frames ARE a snapcompact archive, and mutating one would corrupt the
    replay it exists to carry). And the blanking is in place with a
    ``pruned`` marker, exactly like :func:`prune_tool_outputs`, because the
    session owns its messages and journals the blanking; the runner instead
    relies on :func:`prune_stale_frames`' copy/identity contract.

    ``now_ms`` and ``last_activity_ms`` are MILLISECONDS epoch values,
    matching :func:`prune_tool_outputs` (passing seconds silently disables
    the idle flush). ``victims`` is the boundary's precomputed
    ``StaleSet.frames`` (see :class:`StaleSet`); omitted, it is computed here.
    Returns the number of image blocks replaced.
    """
    if not messages:
        return 0
    resolved_reclaimable: Collection[tuple[int, int]] | None = (
        _reclaimable_frame_positions(messages)
        if isinstance(reclaimable, _UnsetType)
        else reclaimable
    )
    # Victim selection IS the module's retention rule, read off the primitive
    # so "recent" has one definition, and shared with the batch-flush ceiling
    # so the ceiling counts exactly what a flush frees.
    if victims is None:
        victims = _frame_victims(messages, keep_recent_frames, reclaimable=resolved_reclaimable)
    if not victims:
        return 0
    idle = flush or (now_ms - last_activity_ms) >= idle_flush_ms
    sent_end = _sent_prefix_end(messages)
    dropped = 0
    for index in victims:
        message = messages[index]
        if _is_pruned(message):
            continue
        if not idle and index < sent_end:
            # Already sent: a live cache entry may cover it. Leave the frame
            # for the idle flush, the batch flush, or compaction.
            continue
        dropped += _blank_frames(message, index=index, reclaimable=resolved_reclaimable)
    return dropped


def _is_stale_observation(message: Message) -> bool:
    """An observation turn the shed may remove: it carries a frame, or the
    notice a frame prune left in a frame's place.

    The pruned form matters more than the framed one. ``run_compaction_pass``
    prunes frames to ``keep_recent_frames`` BEFORE a caller can shed, so the
    front of the kept tail is always pruned notices, never images; a shed that
    stopped at the first frameless message stopped before it began (review
    round 3, M3). A plain text-only turn (no frame, no notice) is not stale in
    this sense — a text-only benchmark has nothing here to shed, and its
    window is the summary's problem, not deletion's.
    """
    if _has_frame(message):
        return True
    return any(
        isinstance(block, TextContent) and block.text == STALE_FRAME_NOTICE
        for block in message.content
    )


def count_stale_observations(messages: Sequence[Message]) -> int:
    """How many observation turns :func:`shed_stale_frames` could shed
    (framed or pruned-to-notice), the unit its ``limit`` is counted in.

    A compaction marker is excluded even when it carries frames (a snapcompact
    replay does): the shed never removes one, so counting it would hand a
    caller a ``limit`` one too high — the first shed request would then be
    for the count the tail already has, remove nothing, and read as "nothing
    left to shed" (the exact miscount that made the client's shed a no-op).
    """
    return sum(
        1 for message in messages if _is_stale_observation(message) and not marker_exists([message])
    )


def shed_stale_frames(messages: Sequence[Message], *, limit: int) -> tuple[list[Message], int]:
    """Remove whole stale observation turns, oldest first, from the FRONT of
    the kept tail so at most ``limit`` stale observations remain.

    A stale observation is one that carries a frame OR the notice a frame
    prune left behind (:func:`_is_stale_observation`) — the shed operates on
    TURNS, not on the presence of an image, because by the time a caller
    sheds, the oldest turns have already been pruned to notices and are the
    stalest thing in the tail. "Oldest first" means those, never the recent
    frames a screen-driving surface actually acts on. A turn is its
    observation plus EVERYTHING up to the next observation: the reply, and
    any rejected-reply / correction pair that preceded the accepted reply. All
    of it goes with the observation, because a reply that answers an
    observation no longer visible is a decision made about a screen the model
    cannot see.

    The same rule covers a tail whose FRONT is not an observation. The
    compaction cut point may legally land on an assistant reply or on a
    correction message, leaving the end of a turn whose observation is
    already behind the marker; those orphans are shed first. Stopping on them
    instead (the earlier behaviour) stalled the shed for the rest of the
    episode: every pass found a non-observation at the front, removed
    nothing, and the client refused the request as unrecoverable with a dozen
    sheddable turns still in the prefix.

    Never removes the current observation (the last message — without it the
    request has no question), and stops short of a compaction marker in the
    kept tail: content already summarised must not be deleted twice. Returns
    ``(messages, removed)``; the survivors are reused by identity, same as
    :func:`prune_stale_frames`.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    head = 0
    for index, message in enumerate(messages):
        if marker_exists([message]):
            head = index + 1
    tail = list(messages[head:])
    while tail and count_stale_observations(tail) > limit:
        # Everything before the NEXT stale observation is the oldest turn (or
        # the orphaned end of one); never the last message, which is the
        # current observation and the request's only question.
        end = 1
        while end < len(tail) and not _is_stale_observation(tail[end]):
            end += 1
        if end >= len(tail):
            break
        del tail[:end]
    if head == 0 and len(tail) == len(messages):
        return list(messages), 0
    return [*messages[:head], *tail], len(messages) - head - len(tail)
