---
name: classification
description: Turn smart agent hints on or off and troubleshoot them — the decision model that suggests skills, guides and MCP servers per message, plus its cascade, logins, cost and logs.
---

# Smart agent hints: the classification layer

Once per user message a small decision model picks which of the installed skills,
guides, MCP servers, tools, projects — and, on a brand-new unteamed chat's opening
request, teams — are worth offering for that request, and Local Operator appends
a short advisory block to the prompt:

```
<resource_recommendations>
These may help with this request — read the ones that actually fit, ignore the rest:
- guide://tunnel
</resource_recommendations>
```

The layer is ADVISORY: it may not gate a capability, it only adds resources (never
removing one the embedder chose), and it never blocks a turn.

## Turning it on and off

ON by default since 2026-09-18: `values.classification.auto` ships `true`, so a stock
install classifies without being asked. Turning it off is a real off — the prompt is
byte-identical to a harness without the layer, and nothing from the package is imported:

```bash
lop config edit classification.auto false
lop config edit classification.auto true
```

The same switch is `/settings → Smart hints` in the TUI — the tips, this guide and that
page all use that name for it, while the config file calls it the classification layer.
The section is scoped to NEW
sessions, so an edit lands on the next session you start — which is also when the
decision vendor is resolved. In the file every key is `values.classification.<key>`;
the CLI spells it `classification.<key>`, which is what `lop config list` prints:

| key | default | what it changes |
| --- | --- | --- |
| `auto` | `true` | the master switch |
| `vendor` | `auto` | pin one leg: `radient`, `typesafe` or `openrouter` |
| `model` | `""` | the leg's model id; empty uses the leg's own default |
| `timeoutMs` | `1500` | the CALL's deadline, and the breaker's clock |
| `waitMs` | `50` | how long a TURN waits for an answer |
| `maxStateChars` | `6000` | cap on the serialized state |
| `maxCandidates` | `12` | candidates sent per kind (`team` candidates are also capped at `6`) |
| `maxRecommendations` | `3` | resources added per message |
| `teamAutoAttach` | `true` | on a new chat's opening prompt, auto-attach System 1's team pick in the background (`false` = advisory `team:` lines only) |
| `teamAutoAttachTimeoutMs` | `1200` | how long the background auto-attach watcher waits (`0` disables auto-attach waiting; clamped `0`–`10000`) |

Nothing this layer does is drawn into the chat: a suggestion changes the prompt, not
the transcript. The `notice` key is retired — it gated a one-line message in the chat
that has been removed — and it may still appear in `lop config list` as inert.

## Team suggestions (new chats only)

`team` is one resource kind in the **same** `DecisionRequest` as `recommend_skill`,
`recommend_guide`, `recommend_mcp`, `recommend_tool` and `recommend_project` — no
second vendor call or extra network round-trip. Team candidates are offered only
when ALL of these hold:

- the chat is brand-new and still on its opening operator prompt (never a resumed
  conversation or a later follow-up turn);
- no team is attached and none has been attached yet this session;
- teams exist in the exact registry the `team` tool uses, the `team` tool is held
  on this session, and the session can self-attach (top-level, not a subagent,
  confined, side conversation or unattended inventory).

At most **6** `team` candidates (the top 6 by shortlist relevance, bounded
by `maxCandidates` when lower) are sent to System 1 in that same single request.
Each team row is a single-line summary built from registry metadata only (never
hydrated brief files).

Two modes are controlled by `teamAutoAttach`:

- **`teamAutoAttach: true` (default — opening auto-attach).** A background watcher
  rides the **same** classification task the turn already launched — never a
  second vendor call and never extra turn latency (the turn still waits at most
  `waitMs`). If System 1 picks a team within `teamAutoAttachTimeoutMs` (default
  1200 ms) and the session is still on its opening turn — turn lock held, not
  aborted or disposed, no assistant reply emitted yet, latest user query still
  matching, and every eligibility gate above still true — Local Operator attaches
  that exact team (`registry.get_team_by_name`) synchronously on the event loop,
  so `<team>` brief lands in model call #1's system prompt. The watcher shields
  the classification call: a watcher timeout never cancels it, and late
  skill/guide answers still deliver on later steps as usual. Setting
  `teamAutoAttachTimeoutMs: 0` disables auto-attach waiting (auto-attach never
  fires, without error). In this mode `team:` advisory lines are omitted from
  `<resource_recommendations>` on both immediate and late/pending deliveries — a
  hit already carries `<team>`, and a passive line was measured ignored by models.
- **`teamAutoAttach: false` (advisory mode).** Team candidates render in
  `<resource_recommendations>` as token lines like `project:`, with an explicit
  attach hint:

  ```
  - team:<name> — <summary> (attach with team op='attach' name='<name>' if it fits and the user has not declined a team)
  ```

  In advisory mode classification **never** attaches a team. The agent decides
  whether to call `team(op='attach', name='<name>')`, and can ignore the hint
  whenever the user asked not to use a team. Eligibility is re-checked at render
  time on every model step, so attaching (or detaching) a team mid-turn suppresses
  a late-arriving team line.

In both modes, if a failed auto-attach occurs it is rolled back best-effort and
never retried on that session. In the state budget ladder `team` drops after
`project` and `tool` and before `mcp`, `guide` and `skill`. When no team is
suggested — or the layer is off, times out, or finds nothing — degradation is
byte-identical: the prompt is exactly what it was before.

## The cascade, and a login for each leg

Smart hints and other System 1 decisions share this order in `auto` with an empty
`model`. Radient goes first. When it answers, the classifier does not even look up
Google credentials. Otherwise it tries eligible logins in order:

| leg | login | also reads |
| --- | --- | --- |
| Radient | `lop login radient` (OAuth in the browser) | `RADIENT_API_KEY` |
| Gemini Decision 2 on Vertex AI | `lop login google-vertex` | fresh local OAuth access, with the login’s project and location |
| Gemini Decision 2 on AI Studio | `lop login google` | locally saved login key only |
| TypeSafe (Jev) | `lop login typesafe` — API key only, pasted | `TYPESAFE_API_KEY`, `JEV_API_KEY` |
| OpenRouter | `lop login openrouter` (paste a key) | `OPENROUTER_API_KEY`, `OPENROUTER_API_KEY_DEV` |

TypeSafe is decision-only — never offered as a chat model — so `lop login typesafe`
stores the key and leaves session routing alone.

Gemini Decision 2 is a decision API, not a chat model or a new pin. A vendor pin or
nonempty `model` keeps the original routes and excludes both automatic Google steps.
The classifier skips missing credentials and falls through on a failed call, including
when Google rejects a question. Only when **no native route is available** can the
background hints task try Vertex Flash-Lite for structured choices. That answer is
never used for a typed decision. A new local Radient login takes priority on the next
uncached decision. Settings and breakers are per session.

**Google billing and data use.** The classifier sends the decision input and questions
(for hints, the message, context and candidates) to the answering service and any
service tried before it. [Vertex Decisions](https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions/developer-guide)
uses Standard PayGo on the selected Cloud project, not a consumer subscription.
Preview supports `global`, `us` and `eu`, not single regions. The classifier never
switches regions. The multi-region endpoints have no preview data residency commitment.
It does not refresh a stale token, borrow a Google login from another device, or use
an ambient Google key, Vertex API key, or Google AI Ultra subscription.

[AI Studio](https://aistudio.google.com/docs/models/gemini-decision-2#pricing) has
free and paid tiers. **Google can use free-tier inputs to improve its products.**
The classifier cannot tell which tier your login uses. For sensitive data, pin an
approved route (for example `lop config edit classification.vendor radient`) or
turn classification off and start a new session. Google reports token counts,
not an actual charge: unknown cost is not zero. Treat decisions on untrusted input
as signals, not authorization for sensitive actions.

## What it costs, and what it costs a turn

Measured against a real skill library, mostly on the OpenRouter leg:

- **~$0.00006–$0.00018 per call** on the OpenRouter leg — the bill is input tokens, so it
  tracks the roster: an isolated 14-candidate run measured $0.00006, and a full skill
  library ~$0.00018 (the example below is one of those calls, at the low end). The
  preferred Radient leg bills to your own account at its own rate (~$0.00003 per message
  at catalogue scale, per the design doc);
- **0.17–0.87 s** of the vendor's own model time: seven real calls on the OpenRouter leg,
  median ~0.51 s (`scripts/classification_latency_probe.py` re-measures this arm; the
  figure moves with the roster and the route);
- **$0 on a repeat**: answers are cached per session, and a hit reports no spend.

None of that is the turn's latency: a turn waits at most `waitMs` (50 ms) and then stops
waiting. The call keeps running, and an answer that arrives while that turn is still
going can be added to the NEXT model step of the same task, including a harness
continuation. A new user message or steer supersedes that task: its late answer
won't be shown on the new task, though a repeat query can still reuse the cached
answer. A slow or dead leg therefore adds no delay beyond the wait, plus tens of
milliseconds once on a first message.

## Which leg served the call

Every call a leg answered is logged at INFO in the session's log file
(`~/Library/Logs/local-operator/` on macOS, `~/.local/state/local-operator/logs` on
Linux):

```
classification: vendor=openrouter model=- tokens=1403/122 cost=$0.000059 latency=0.378s resources=0
```

`vendor` names the leg that answered, `resources` how many suggestions came back, and
`tokens`/`cost`/`latency` are that call's own figures. `model` is always `-`: a
recommendation carries no model id, so the field reports its absence rather than the
leg's default. A cache hit keeps the vendor and reports `-` for the tokens and the cost,
because it spent nothing.

Two other lines answer the rest. `classification: no recommendation within 50 ms; the
turn continues without one (a late answer is only useful on a later step of the same
task)` (INFO) is the
ordinary result whenever the vendor outruns the budget. `classification: no
recommendation (skipped=…)` (DEBUG) names why: `no-vendor` (no leg held a credential),
`circuit-open`, `timeout`, `error`, `empty-roster` (nothing installed) or `disabled`
(the switch is off).

## Troubleshooting

1. **No suggestions.** Check `auto` has not been switched off and that a leg holds a
   credential (`lop login-status`). An empty answer is not a failure — the block appears
   only when the model actually picked something. If you see `no-vendor`, check the
   pin, model override and login eligibility above, then try a new session.
2. **One leg misbehaving is survivable.** A leg answering 5xx or 429, or one whose key
   expired, does not break the layer — that call moves to the next leg and the layer
   reports the answer it got.
3. **Every leg failing repeatedly** opens the session's circuit breaker after 3
   consecutive failures, which stops the calls for that session instead of paying a
   dead vendor on every message. Start a new session once the cause is fixed.
