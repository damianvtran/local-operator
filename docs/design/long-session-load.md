# Design brief: long-session loading — tail-first reads, retained index parses, and a detail cutoff

STATUS: **load-path fixes shipped** (local-operator #5955 `868aaa23d83a`; local-operator-ui
#2732 `57da81b20e4f`). **Detail-cutoff truncation: POC + recommendation only, not implemented** —
§5 states the options, the retention contract and the recommended first slice.

Session under study: the operator's live `aida` conversation (`439818272d84`) —
`transcript.jsonl` **493.5 MB / 296,189 lines** (2026-12-26). Numbers below were measured on
this Mac (many agents running concurrently, so absolute ms move ±40%; ratios are the signal).
Every measurement ran against an APFS clone of the transcript in an isolated `lop serve` rig
(127.0.0.1:18998/18999) — never against the live session directory.

## 1. Measured baseline (before)

| Path | Result |
|---|---|
| `read_transcript_page` tail page, in-process (100 rows) | 18–40 ms |
| `GET /history?limit=100` (rig) | 2.5 s cold / 1.9 s warm, 2.2 MB |
| `GET /history?limit=12&condensed=1&open_frame=1&journal_order=1` (UI refresh shape) | 0.46–1.6 s, **3.7–3.9 MB** (1,292 entries + 1,108 collapsed segments) |
| `GET /sessions/{id}` snapshot (rig) | 0.86–3.9 s, 2.6 MB |
| SSE `/events?open_frame=1&condensed=1…` first snapshot frame | 0.30–0.69 s, 66 KB |
| `transcript_index._read_raw` + `_index_from_raw` (cold, fresh process) | **5.5 s + 6.3–16.8 s** |
| `transcript_index._scan_full` (296k rows) | **82 s** (spread over `_classify`, `condensed_projection`, `RowTable.append`, validators; no single hotspot) |
| `refresh_index` after 1 appended row, warm memo | 115–230 ms (first call 3.2 s) |
| `page.read` after an append (`page_cache` miss) | **229–262 ms** per refresh |
| parse-memo eviction experiment | remember the aida index (79.6 MB est.) + 4 small sessions → aida evicted → `_read_indexed` re-hydrates in **12.8 s** |
| `valid_source_projection_facts` (296k facts) | 3.0 s tottime / 5.0 s cum (profiled) |
| `row_table.from_facts` (296k appends) | 6.9 s cum |
| `condensed_projection` from_payload (970 runs) | 5.0 s cum (`sanitize_intent`→`sanitize_prompt_line` 2.5 s for 59,845 calls; `_dedupe_normalized_intents` 3.25 s) |
| Renderer @6,000 held records: new tool row | 9.4 ms (reducer 6.3, projection 2.2) |
| Renderer @6k: new assistant message / per-token `askLayout` scan | 4.2 ms / 0.050 ms |

## 2. Root causes

- **R1 — parse-memo eviction.** `transcript_index._PARSED` held ≤4 sessions
  (`_PARSED_SESSIONS = 4`, plain LRU) under 128 MB rest / 320 MB ceiling budgets. A daemon
  hosts dozens of live session runtimes; any 4 other sessions' refreshes evicted the huge
  aida parse, so its next refresh re-hydrated the 161 MB snapshot: 12.8 s of GIL-held CPU.
- **R2 — hydration cost.** Validators and re-sanitizers run over the whole 296k-row document
  on every cold hydrate (`_index_from_raw`), none of it needed for a tail read.
- **R3 — page cache dies on append.** `page_key` includes file identity (size/mtime); every
  new message ⇒ miss ⇒ re-read/re-decode the 2.2 MB tail page (~0.25 s).
- **R4 — condensed tail page still ships in-between detail.** 1,292 entries / 3.9 MB for the
  last 12 turns: 1,087 assistant rows (median 1.6 KB, 706 with tool_calls), 94 tool rows,
  1,108 collapsed segments. Intermediate prose is never folded. → §5.
- **R5 — renderer O(N) per token/append.** `buildRows` 5 passes + Map per structural append;
  per-streamed-token `askLayout` `records.some`, `sameStampFacts`, `settlements` scan,
  `records.slice()` copies; `applyHistoryPage` rebuilt a Map.

## 3. What shipped

local-operator #5955 (`868aaa23d83a`, files: `session/transcript_index.py`,
`session/row_table.py`, `session/condensed_projection.py`, `ansi.py`,
`session/transcript.py`, `session/page_cache.py` + tests):

1. **Cost-aware parse-memo retention** — 64-slot cap, cheapest-first eviction, same byte
   budgets/ceiling/idle timer. The reproduced eviction scenario now retains the big parse.
2. **Faster cold hydration** — single-pass `valid_source_projection_facts`, merged rows/ranges
   validation, `RowTable.from_validated_facts`, tightened append/build, origins hint passed,
   character strip + memoised pure `normalize_intent`, ASCII fast path in
   `ansi.sanitize_prompt_line`. Output digest byte-identical on the 296k-row fixture.
3. **Tail page reuse across appends** — `TailAnchor` (blake2b over the decoded suffix);
   after an append the reader verifies the suffix digest, decodes only appended bytes and
   fills the remaining `limit` from the cached rows; re-anchors to the oldest kept row with
   an 8 MiB suffix cap; any mismatch/inode change/cursor request falls back to a full read.

local-operator-ui #2732 (`57da81b20e4f`, files under `features/chat/canonical/` +
`scripts/long-session-pane-cost.test.mjs`):

4. **Incremental renderer work** — `buildRows` rebuilds only from the span open at the first
   changed record (reusing prefix rows); journal-order fast path compares anchor projections
   only; `hasAskResponse` hint instead of `records.some(...)` per token; indexed stamp
   compare; memoised `journalLookupIds`. Rendered rows equal a fresh build (differential fuzz
   10,800 edits + the new test).

## 4. Measured after (same fixture, back-to-back)

| Path | Before | After |
|---|---|---|
| `_index_from_raw` after `_read_raw` (fresh process) | 19,687 ms | **7,898 ms** (~2.5×; end-to-end with the unchanged `_read_raw` JSON parse ≈ 1.3×) |
| parse-memo eviction scenario | evicted after 4 small sessions → 12.8 s re-hydrate | **retained** (5 entries) |
| post-append cached tail load | median 153.5 ms | **median 58.7 ms** (quiet run 16.3 ms); anchor suffix flat over 300 appends (was 3.70 MB → bounded ≤ 1.02 MB) |
| Renderer new tool row @6k held records | 9.4 ms | **1.4–1.6 ms** |
| Renderer new assistant message @6k | 4.2 ms | **1.0–1.1 ms** |
| Renderer per-token `askLayout` scan @6k | 0.050 ms | **0.001 ms** |
| `journalLookupIds` @6k | 0.11 ms/call | 0.07 ms/call, 0 on repeat |

Not changed (measured, little gain): `records.slice()`/`rows.slice()` per token (0.003 ms),
`collapseRowsKey` over the 60-row window (0.007 ms), settlements comparator (0.013 ms).
Not attempted here: `_scan_full` (82 s, only paid when an index must be rebuilt from zero).

## 5. Truncation / detail-cutoff POC (recommended next slice, not implemented)

### 5.1 What the file actually is (full-file tally, 500.0 MB / 296,915 rows at 2026-12-26 end-of-day; it grew from 493.5 MB / 296,189 lines during the study)

| class | MB | rows |
|---|---:|---:|
| tool results (`message`, role tool) | 189.1 | 89,994 |
| assistant messages | 108.9 | 70,213 |
| peer_message | 66.1 | 21,778 |
| `frontend_state_checkpoint_v1` (custom) | 36.3 | 54 |
| session_state | 24.5 | 7,586 |
| team_bridge_message | 18.6 | 6,551 |
| compaction | 11.5 | 536 |
| user messages | 9.5 | 1,546 |
| `file_provenance_native_v1` + `file_provenance_native_call_v1` | 14.7 | 48,472 |
| `completion_attention` + `attention_started` | 10.7 | 40,827 |
| `session_spend.v1` + `session_channel_spend.v1` | 4.1 | 4,144 |
| everything else (wake/job/ask/monitor prompts, triggers, notices, …) | 6.0 | 5,214 |
| **total** | **500.0** | **296,915** |

~80 % of the file is in-between machinery (tool results, progress prose, peer/bridge traffic,
state rows); user messages are ~2 %.

### 5.2 What a condensed tail page ships today

Last 12 turns (covers ~5 days of this busy session): 1,292 entries / 2.33 MB + 1,108 collapsed
spans / 1.58 MB. Roles: assistant 1,087 (1,011 with prose, 706 with tool_calls: bash 499,
send 201, eval 182, sessions 135, bridge 116, read 86, ask 47…), tool 94, ask_response 42,
user 29, ask_withdrawn 5, peer_message 5, session_incident 2, plus 28 other rows
(completion_attention 11, ask_timeout 4, supplement_v1 4, session_state 3, monitor_prompt 2, …).

A **key-details-only** projection of that same page (user rows + last assistant answer per
turn + ask rows + incidents) = **106 entries / 0.17 MB** — ≈ 8 % of the entry bytes. Plus
~12 turn-digest rows instead of 1,108 collapsed segments ⇒ page ~3.9 MB → ~0.3 MB (≈ 92 %
smaller).

### 5.3 Candidate policies (each independently switchable, layered on the existing
condensed/collapsed-span machinery; the transcript on disk is never rewritten)

- **P1 Turn digest beyond a detail horizon.** Turns older than H recent turns (or older than
  T days / beyond the loaded window) render as: user message + one digest line ("Worked for
  3m 12s · 41 actions · 6 files") + the final answer. Drop intermediate assistant prose, tool
  rows and subagent details from the page. Expand fetches the original rows on demand via the
  existing `/history/span` (and `?around_id=`).
- **P2 Bound per-item detail.** Clip tool output bodies over a length (keep head/tail, size,
  pointer); large `details` blobs → attachments (existing `row_clip` / wire clipping layers —
  extend, don't duplicate).
- **P3 Subagent digest.** Keep subagent status/cost/final report; drop internal steps past
  the horizon; expand fetches them.
- **P4 Noise drop.** Fold superseded `session_state` / attention rows / channel-spend customs
  (session_state alone is 24.5 MB) — the same rule `compact_file` already applies on disk for
  superseded custom types.

### 5.4 Retention contract ("keep key details, be able to go back")

Always kept in a digest turn: user message; final assistant answer(s); ask/decision rows
(`ask_response`, `ask_withdrawn`, `session_incident`); checkpoint rows; files/artifacts
created or edited (`file_provenance`); PR/commit references; the worked-time and action-bucket
facts `condensed_projection` already produces (`TurnSummaryFacts`). Everything dropped stays in
the transcript and is re-fetched on expand or search. A digest is additive metadata (ids +
facts), never a lossy rewrite.

### 5.5 Recommendation

Implement **P1 + P4 first** (smallest risk, biggest cut: one page ~3.9 MB → ~0.3 MB on aida),
behind the existing `condensed` negotiation so older clients and the live tail keep today's
bytes. P2/P3 next, reusing the wire clipping already present. Validate against the parity
tests (`condense.parity.json`, `quiet-groups.parity.json`) plus new parity cases for digest
turns, and check the pane still reads as one conversation (user → worked-for → answer).

## 6. Non-goals of this note

No API/response-shape change; no session-format change; no new dependency; `_scan_full` and
the `_RESIDENT` policy untouched; no evidence artifacts committed (measurement commands and
numbers are inline here and in the two PRs).
