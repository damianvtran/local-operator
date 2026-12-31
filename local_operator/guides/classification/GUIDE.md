---
name: classification
description: Turn smart agent hints on or off and troubleshoot them — the decision model that suggests skills, guides and MCP servers per message, plus its cascade, logins, cost and logs.
---

# Smart agent hints: the classification layer

Once per user message a small decision model picks which of the installed skills,
guides, MCP servers, tools and projects are worth offering. Team recommendations
are opt-in. Local Operator appends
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
| `teamAutoAttach` | unset | primary model chooses; `true` opts into System 1 pre-call attachment, `false` into advisory `team:` lines only |
| `teamAutoAttachTimeoutMs` | `1000` | max pre-model-call wait for opening auto-attach inside the parallel knowledge-block gather (capped by classification `timeoutMs` and raced against turn abort/Esc; `0` or a negative integer disables auto-attach → advisory mode; clamped `0`–`10000`) |

Nothing this layer does is drawn into the chat: a suggestion changes the prompt, not
the transcript. The `notice` key is retired — it gated a one-line message in the chat
that has been removed — and it may still appear in `lop config list` as inert.

## Team selection

**Default (unset):** the primary model chooses. In an eligible unteamed chat it
gets one short instruction, not a roster. For substantial work it should first
verify the target using the request, attachments and investigation as needed.
List teams only if needed, attach a clear match before implementation and
continue with it. Respect ask-first requests; stay solo for simple tasks,
uncertainty or refusal. No team candidates or team question go to System 1,
and the normal `waitMs` applies. This guidance requires both `list` and `attach`.
`auto: false` disables automatic guidance and classification, not explicit `/team`.

**Opt-in:** `team` is one resource kind in the **same** `DecisionRequest` as `recommend_skill`,
`recommend_guide`, `recommend_mcp`, `recommend_tool` and `recommend_project` — no
second vendor call or extra network round-trip. Team candidates are offered only
when ALL of these hold:

- the chat is within the early operator-message window and has not declined a team;
- no team is attached and none has been attached yet this session;
- teams exist in the exact registry the `team` tool uses, the `team` tool is held
  on this session, and the session can self-attach `team(op='attach')`.

Team self-attach and suggestions apply to conversation-owning sessions across
TUI, desktop/web, mobile and mobile relay / remote prompts, headless `exec`
(including `--tools` and profile `tools:` inventories that hold `team`), SDK
`declared` inventories, agent-spawned `sessions(op='spawn')` workstreams and
agent-shell `exec` runs, and mesh peer sessions. Approval posture (an unattended
or non-tty inventory) is not a boundary; the declared `tools` and `ops` scopes are.
Excluded: `task` subagent children, construction-time confined sessions, side
conversations, disposing/closing sessions, server-owned configuration runs and
Computer Copilot sessions, sessions whose held tools omit `team`, and sessions
whose declared `ops` scope on `team` excludes `attach` (an `ops` scope that omits
`attach` but includes `detach` still binds `team_control` for detach, without
suggestions or auto-attach). `team` tool self-attach itself works on any turn of
an eligible session; suggestions and auto-attach require early eligibility.
Explicit user refusal ("do not attach a team") always wins over both.

At most **6** `team` candidates (the top 6 by shortlist relevance, bounded
by `maxCandidates` when lower) are sent to System 1 in that same single request.
Each team row is a single-line summary built from registry metadata only (never
hydrated brief files).

Modes are controlled by `teamAutoAttach` and `teamAutoAttachTimeoutMs`:

- **`teamAutoAttach: true` and `teamAutoAttachTimeoutMs > 0` (opt-in pre-model-call auto-attach).**
  On the first eligible opening operator prompt, the single System 1 classification
  call — which already runs in the parallel `asyncio.gather` inside knowledge-block
  selection alongside skill/index lookup, never a second vendor call or extra round-trip —
  gets up to `teamAutoAttachTimeoutMs` (default 1000 ms) of pre-model-call wait instead
  of `waitMs`, **only when the built opening classification request actually contains
  at least one `team` candidate** (an empty `teams/` store or a filtered request carries
  no team candidates, so it keeps stock `waitMs` and never arms). The widened wait is
  capped by the classifier's own `timeoutMs` deadline and raced against the run's
  `AbortSignal`: `session.abort()` (TUI Esc / Stop) ends the wait within milliseconds
  and cancels the in-flight vendor call rather than blocking Stop for the budget.
  A fast answer returns immediately: the turn never sleeps out the full
  budget. If System 1 returns a non-skipped answer in budget with a `team` pick, Local
  Operator re-checks all opening guards (turn lock held and `_operator_turn_open`, not
  disposed or aborted, **`_steering_queue` empty** so no queued operator steer is
  overridden, `_team_suggestions_eligible()` still true, no assistant reply yet, and
  latest real user text matching the admitted query) and resolves
  `registry.get_team_by_name` (exact match), calling `attach_team` synchronously on the
  event loop **before the classification leg returns to the gather**. Because model
  call #1's `system_blocks` are built and frozen only after that gather finishes, `<team>`
  brief and the team manager speaker are in **model call #1's own `request.system_blocks`**
  — 0 tool calls, no mid-stream persona swap, never only a `[session-state]` delta, and
  never persisted on a 1-call turn that the model never saw.

  This pre-call wait and attach attempt happen **at most once per task** (re-renders of
  the opening task never pay a second extended wait). A budget timeout never cancels the
  shielded classification call: it keeps running for normal late harvest of skills,
  guides, and `team:` lines, while turn 1 continues unteamed.

  **`team:` advisory lines are suppressed only when a team is actually attached** (or
  another suggestion gate turns false, such as an explicit detach/decline, a later user
  message, or loss of `team` self-control eligibility). They are never stripped merely
  because `teamAutoAttach` is true: if auto-attach missed its budget, did not fire, was
  declined by the guards, or arrived on the Vertex-hints detached route, a `team:` line
  still renders normally on current or later renders while the session remains unteamed
  and eligible — zero silent drops and zero timeout dead zone.

  Opting out: set `teamAutoAttach: false` or `teamAutoAttachTimeoutMs: 0` for advisory
  mode; say "do not attach a team" (or similar) in the prompt (System 1 respects explicit
  opt-out, and a steer queued before classification resolves also blocks auto-attach);
  or detach afterwards via `team(op='detach')` or `/team clear` (which suppresses further
  team suggestions for the rest of that session).

- **`teamAutoAttach: false` or `teamAutoAttachTimeoutMs: 0` (suggestion-only advisory mode).**
  Auto-attach never runs and there is **zero extra pre-call wait**: the foreground waits
  only the stock `waitMs` (default 50 ms). Team candidates render in
  `<resource_recommendations>` while the session is unteamed and eligible, with an explicit
  attach hint:

  ```
  - team:<name> — <summary> (attach with team op='attach' name='<name>' if it fits and the user has not declined a team)
  ```

  In advisory mode classification **never** attaches a team. The agent decides
  whether to call `team(op='attach', name='<name>')`, and can ignore the hint
  whenever the user asked not to use a team. Eligibility is re-checked at render
  time on every model step, so attaching a team suppresses a late-arriving `team:`
  line (and detaching again keeps suggestions off for that session).

For `teamAutoAttachTimeoutMs`, integer values are clamped to `0`–`10000` ms (negative
integers clamp to `0`, which selects advisory mode); booleans and non-digit strings fall
back to the `1000` ms default. `teamAutoAttach` uses `strict_bool` parsing. If an attempted
auto-attach raises partway through `attach_team`, it is rolled back best-effort
(`attach_team(None)`), marked `_team_ever_attached` so it is never retried on that
session, and logged at warning without failing the turn. In the state budget ladder `team`
drops after `project` and `tool` and before `mcp`, `guide` and `skill`. When no team is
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
