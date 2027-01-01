# The classification layer: a swappable decision-model vendor for resource recommendations

Status: design + interface contract, 2026-09-18. This file is the contract three
implementation slices code against (core package, harness wiring, Radient server route).
Landing it in the same change as the code keeps the contract reviewable.

## 1. Why

Every semantic decision the harness makes today is a hand-tuned threshold, a hand-written
keyword table, or a sub-millisecond linear model:

- skill/guide selection — hashed char-ngram cosine + Jaccard with an absolute cut at 0.19
  (`skills/index.py:480`, `skills/embeddings.py:189`), a backend the module itself documents at
  ~71% recall on an independent query set with "selecting nothing is the expensive failure mode"
  (`skills/embeddings.py:144-176`).
- MCP server advertisement (`mcp/resources.py:272-338`) — ~200 lines of lexical weights plus an
  embedding fallback with two hand-tuned scalars (0.42 / 0.08).
- role suggestion (`tools/agent_tool.py:697-712`) — deliberately uncut at `threshold=0.0`.

A decision model ("Jev", TypeSafe's System One) changes the shape of the problem: you send a
state plus a set of *typed questions* and get typed answers back — a `choice` from named options
with a probability distribution, a `noul` yes/no probability, or a `score` over ordered levels.
It cannot generate prose, and it cannot invent an option. Measured on 31 labelled PEP-tier cases:
31/31 correct with the rubric carried in the option descriptions, 17/31 without it, p50 0.20 s,
~$0.00005 per call **on that evaluation arm** — a mid-2026 Jev measurement at that model's own
pricing, not the cost of the routes that ship now. The live figure is
`~$0.00006–$0.00018 per call` by roster (§12 records the input-token arithmetic, and
`guide://classification` states the shipped range).

This layer does not replace those heuristics. It runs **beside** them, once per user message,
and adds a short, advisory list of resources the agent may want to read. Every existing
selection path keeps working, unchanged, when the layer is disabled or the vendor is down.

## 2. Scope of this change

In scope:

1. `local_operator/classification/` — a vendor-agnostic decision client (Jev today, another
   model tomorrow) with a cascade: **Radient → TypeSafe → OpenRouter**.
2. Skill, guide, MCP-server, tool, project and opt-in team recommendations,
   rendered as a short advisory block, computed once per user message.
3. An API-key-only login for the TypeSafe (Jev) provider, kept out of the chat model list.
4. Configuration keys, cost logging, and metering.
5. The Radient server-side `POST /v1/decisions` route that makes the first cascade leg real.

Out of scope (deliberately, and recorded so nobody assumes otherwise): the embedder selection
paths, the approval gate, incident classification, compaction, subagent tier choice. Those are
separate decisions with their own gates; this change builds the substrate they would use.

## 3. Vendor contract

The three native vendors accept the same request body — TypeSafe's native shape — and return the
same answer shape. Typed consumers always use that cascade.

Automatic **resource suggestions** can use an existing Google Vertex sign-in when no native
provider (Radient, TypeSafe or OpenRouter) is available. Vertex runs in the background: neither
its credentials nor inference extend the model step's wait. A completed hint can be picked up on
a later step of the same task. A native request failure keeps the native roll-forward; it does not
authorize Vertex. Explicit classifier vendor/model settings also keep their native routes.

Vertex uses Gemini 3.1 Flash-Lite with minimal thinking in the project chosen at login, subject to
that project's quota and billing. It accepts only fresh local OAuth, never an API key, an ambient
project, a borrowed or delegated sign-in, or OAuth from a different provider. If the bearer needs
renewal, the hint is skipped; ordinary chat can still renew it. A newly available Radient login
or key is rechecked before a fallback can send. Vertex returns only a listed resource (or `none`),
not calibrated confidence or probabilities, and cannot answer the typed `decide` API.

```jsonc
// POST <endpoint>,  Authorization: Bearer <key>,  Content-Type: application/json
{
  "model": "jev-1.13",              // vendor-specific id; see the table
  "state": "…" | { … } | [ … ],     // string, object or array of strings
  "questions": {
    "recommend_skill_flagship": {
      "type": "choice",
      "instructions": "…",
      "criteria": { "opt-a": "one-line description", "opt-b": "…", "none": "…" }
    },
    "needs_skill_flagship": {
      "type": "noul",
      "instructions": "…",
      "criteria": { "true": "…", "false": "…" }
    }
  }
}
```

```jsonc
// 200
{
  "model": "jev-1.13-20260917",
  "answers": {
    "recommend_skill_flagship": {
      "type": "choice",
      "choice": "opt-a",
      "probabilities": { "opt-a": 0.91, "opt-b": 0.05, "none": 0.04 },
      "confidence": 0.88
    },
    "needs_skill_flagship": { "type": "noul", "noul": 0.94 }
  },
  "usage": { "input_tokens": 812, "output_tokens": 41, "cost": 0.000034 }
}
```

Errors: `401` bad key, `404`/`400` wrong endpoint or body, `422` schema failure (the body names
the offending field), `429` rate limited, `529` upstream overloaded. All are treated as
"vendor unavailable, try the next leg" — never as a user-visible failure.

| leg | endpoint | model id | credential |
| --- | --- | --- | --- |
| `radient` | `https://api.radienthq.com/v1/decisions` | `jev-1.13` | Radient OAuth session (`AuthStore.get_api_key("radient")`), else `RADIENT_API_KEY` |
| `typesafe` | `https://api.typesafe.ai/v1/systemone` | `jev-1.13.0` | `TYPESAFE_API_KEY`, else `JEV_API_KEY` |
| `openrouter` | `https://openrouter.ai/api/alpha/decisions` | `typesafe/jev-1.13` | `OPENROUTER_API_KEY`, else `OPENROUTER_API_KEY_DEV` |

Notes that matter:

- OpenRouter **rejects** this model on `/api/v1/chat/completions` with a 400 naming
  `/api/alpha/decisions`. Do not "simplify" the OpenRouter leg onto the chat path.
- OpenRouter's alpha route validates `choice.criteria` values as **strings**. The rich
  `{what, includes, not_for}` object form that TypeSafe's own docs show for a `choice` is
  rejected there with `invalid_type: expected string, received object`. Send strings.
- A `score` question's `criteria` is an **array** of level descriptions, not a map.
- TypeSafe reports `usage.cost`; OpenRouter does too, and that inline figure wins.
  Radient's decision route does NOT: it sends `{input_tokens, output_tokens}` and states
  the call's exact charge in a top-level, versioned `cost` object (`{v, amount_usd, basis,
  units, unit, unit_price_usd, price_version, ...}` — measured on the wire 2026-10-16),
  which the parser reads through `clients/radient_cost.cost_from_payload`. There is NO
  configurable price row for a decision model to fall back to (Radient's listing carries
  no `jev-1.13` row, `/v1/prices` has no inference table, OpenRouter's public listing has
  no `typesafe/jev-1.13` price, models.dev does not cover the id — all checked 2026-10-16),
  and none is needed: the server's own figure is the settled charge, a listing is only an
  estimate of it. When neither source states an amount the figure is UNKNOWN, and is
  reported as unknown; never invent a number, and never call unknown zero.
- Rate limit on our OpenRouter key is 0.5 req/s. One call per user message, plus the session
  cache and the circuit breaker, is what keeps that honest.

## 4. Module contract (`local_operator/classification/`)

```python
# local_operator/classification/__init__.py — the ONLY public surface

QuestionKind = Literal["choice", "noul", "score"]

@dataclass(frozen=True)
class Question:
    id: str
    kind: QuestionKind
    instructions: str
    criteria: dict[str, str] | tuple[str, ...]      # map for choice/noul, array for score

@dataclass(frozen=True)
class Answer:
    id: str
    kind: QuestionKind
    value: str | float                              # choice id, noul probability, score value
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None

@dataclass(frozen=True)
class DecisionRequest:
    state: str | dict[str, Any]                     # already bounded; see §5
    questions: tuple[Question, ...]

@dataclass(frozen=True)
class DecisionResponse:
    vendor: str                                     # "radient" | "typesafe" | "openrouter"
    model: str
    answers: dict[str, Answer]
    input_tokens: int | None = None     # None = the vendor sent no usage, NEVER a fabricated 0
    output_tokens: int | None = None    # (0 is a real figure: Radient bills with output zero)
    cost_usd: float | None = None
    #: `usage.cost` and the top-level `cost.amount_usd` are ABSOLUTE USD for THIS call
    #: (micro-USD = x1e6), not token rates — no per-1k/per-1M conversion on this path.
    #: Carries the leg's own basis when it stated one (a `quote` is `estimated` and must
    #: never print as a charge); `None` for the inline `usage.cost` path.
    cost_basis: str | None = None
    latency_s: float = 0.0

class DecisionVendorError(RuntimeError):
    """Any leg failing to produce a usable answer; the cascade catches this and moves on."""

class DecisionVendor(Protocol):
    name: str
    #: Credential resolution is per-vendor because Radient's is an OAuth session
    #: held in AuthStore while the others are plain credential rows.
    async def credential(self, config_dir: Path | None) -> SecretStr | None: ...
    async def decide(self, request: DecisionRequest, *, timeout_s: float) -> DecisionResponse: ...

async def resolve_vendor(
    config_dir: Path | None,
    settings: Mapping[str, Any] | None = None,
) -> DecisionVendor | None:
    """First available leg honouring `values.classification.vendor`; None when none is usable."""

def vendor_status(config_dir: Path | None, settings: Mapping[str, Any] | None = None) -> list[tuple[str, bool]]:
    """[(vendor_name, available)] for diagnostics and tests. Never performs I/O."""
```

Recommendation layer (same package, `recommend.py`):

```python
ResourceKind = Literal["skill", "guide", "mcp", "project", "tool", "team"]

@dataclass(frozen=True)
class Candidate:
    kind: ResourceKind
    name: str                       # skill/guide name, MCP server id, tool/project/team name
    description: str                # harness-owned text only (see §6 security note)
    resource_url: str               # "skill://x" | "guide://x" | "mcp://x" | "tool://x" | "project:<name>" | "team:<name>"

@dataclass(frozen=True)
class RecommendationRequest:
    user_message: str
    context: str | None
    candidates: Sequence[Candidate]
    max_recommendations: int = 3

@dataclass(frozen=True)
class Recommendation:
    resources: tuple[Candidate, ...] = ()
    block: str = ""                 # "" means "inject nothing"
    vendor: str | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None    # None = no figure (a cache hit, a skipped pass,
    output_tokens: int | None = None   # or a 200 with no usage) -- never a fabricated 0
    latency_s: float = 0.0
    skipped: str | None = None      # "disabled" | "no-vendor" | "empty-roster" | "timeout" | "error" | "circuit-open"

class ClassificationService:
    def __init__(self, *, config_dir: Path | None, settings: Mapping[str, Any] | None = None) -> None: ...
    @property
    def enabled(self) -> bool: ...
    @property
    def vendor_name(self) -> str | None: ...          # resolved lazily, cached for the session
    async def recommend_resources(self, request: RecommendationRequest) -> Recommendation: ...
    # NOTE: there is no ``notice()`` any more. It rendered one line per user message and the
    # harness painted it into the transcript; that surface is deleted (§7 step 4), so the seam
    # is ONE method. A host's own classifier that still publishes ``notice`` is simply never
    # asked for it.
```

`recommend_resources` contract, precisely:

- Returns `Recommendation()` (empty, `skipped` set) rather than raising, for every failure mode.
- Never calls a vendor when: the setting is off, the cascade has no available leg, the candidate
  list is empty, or the circuit breaker is open.
- Caches by `sha256(user_message + candidates_digest)` in a bounded per-session LRU (64 entries),
  taken over the roster AS SENT — i.e. after `maxCandidates` has been applied, so a roster change
  that never reaches the request body cannot force a paid re-call. The key covers the ROSTER, not
  the whole body: `context` and the `maxStateChars` rung are body inputs outside it (both benign
  today — no caller supplies `context`, and the rung is a session setting);
  a cache hit costs nothing and must be visible in the returned `latency_s` as ~0.
- Opens the circuit breaker after **3 consecutive failures** (transport error, 401/403, 429, 529,
  or a 5xx) and leaves it open for the rest of the session. A 422 (our request was malformed) is
  NOT a transport failure: it disables only that question shape for the session and is logged
  loudly, because it is a bug in this layer, not weather.
- Runs under `values.classification.timeoutMs` (default 1500). On timeout: empty recommendation,
  `skipped="timeout"`.
- Is safe to call concurrently; one in-flight call per (session, cache key) is enough.

## 5. Context budget — the 32k input window and the truncation policy

The model's input window is **32k tokens** (operator, 2026-09-18). Until then this section said
"64k tokens (32k for `state` plus the longest question)", which nothing had measured — no vendor
surface reports a 64k window for `jev-1.13`. Our own ceiling is far below the window regardless,
because the entire point is to be cheap: a recommendation that costs more than the resources it
saves is a net loss.

FAILURE POLICY: SILENT WITHOUT A PROVIDER, LOUD WITH ONE (added 2026-09-18)
--------------------------------------------------------------------------

The layer is advisory, so its failure modes must never reach the user. Two cases, and
they are not the same case:

* **No provider has a credential.** Nothing to ask. The wiring asks the service for
  this (`ClassificationService.provider_available`) and returns without a request and
  without a decision call. The probe is a credential resolution — the same one the
  cascade would do, cached per session, and NOT purely local: an expired Radient OAuth
  grant can be refreshed over the network (`cascade.resolve_vendor`) — so it is awaited
  INSIDE the `waitMs`-bounded task, never in front of it. An install that never logs into
  a recommender therefore places no decision call and appends no block,
  and its prompt is byte-identical to a build without the layer. The turn waits for the
  probe itself: nothing once resolution is warm, and at most the remainder of `waitMs`
  when a cold resolution outlives it.
* **A provider is configured and the call fails.** That is an incident the operator
  can act on, so it is a WARNING, and it says enough to act on: the cascade walks
  every leg first, then walks the whole list ONE more time when EVERY failure in that
  walk was a retryable kind (`transport`, `server`, `overloaded`, `rate-limit`) — a blip
  is cleared rather than punished, while a leg that answered `auth` is never re-asked —
  and the resulting warning names the per-leg attempt counts, the kind and the elapsed
  time. It repeats at most
  `CIRCUIT_FAILURE_THRESHOLD` times per session: after three consecutive failed
  messages the breaker opens and later messages short-circuit before any call.

The retry is a second WALK of the leg list, never a retry loop inside one leg, so a
dead leg still costs one attempt and the next leg is reached immediately — failover
stays fast, and only a failure that no leg could answer is reconsidered.

MEASURED AT CATALOGUE SCALE (2026-09-18, this branch, defaults for `maxStateChars` and
`maxCandidates`, a 537-resource roster — 500 skills, 30 guides, 7 servers — each skill and guide
carrying a realistic ~85-character description, and an 8×-repeated user message): state 3 279
chars, question options 3 170 chars, question instructions 449 chars, i.e. **6 898 chars ≈ 1 724
tokens ≈ 5.3% of the 32 768-token window**. What bounds this is the candidate cap, not the window:
at `maxCandidates: 40` the same roster produces 13 887 chars ≈ 3 471 tokens ≈ 10.6%. Hundreds of
skills are affordable, and `maxCandidates` is the operator's lever.

THE SAME ROSTER IS BUILT IN THE TEST, and the figures above are that test's own measurements:
`tests/unit/classification/test_context.py`'s `_catalogue_roster()` builds those 537 rows and both
budget tests assert EQUALITY against these component figures (3 279 / 3 170 / 449, and 5 336 /
8 102 at 40 a kind), so a change on either side fails a test rather than drifting quietly. (Three
review rounds moved these numbers: round 1 found toy one-line descriptions and a `<= 3000` bound
that accepted a 5× regression, round 2 found the doc and the test quoting different rosters, and
round 3 found the cap-40 test still building the older 530-row roster with the 7 server rows
missing.)

Non-negotiable: **the transcript is never sent.** Not the history, not the compaction summary,
not tool results. What goes out is:

```jsonc
{
  "request": "<the newest user message, bounded>",
  "context": "<optional short representative context, bounded — see below>",
  "candidates": {
    "skills": ["name: description", …],
    "guides": ["name: description", …],
    "mcp_servers": ["name: description", …],
    "projects": ["name: <status> · <description>", …],
    "tools": ["name: <description>", …],
    "teams": ["name: <summary>", …]
  }
}
```

Budgeting, applied in this order until the serialized state fits `values.classification.maxStateChars`
(default 6000 chars ≈ 1.5k tokens):

1. drop `context` entirely;
2. trim each candidate line to 120 chars, then to 60;
3. drop the lowest-priority candidate kind (project → tool → team → mcp → guide → skill);
4. truncate `request` to the remaining budget, appending `" …[truncated]"`.

`context` is whatever short, representative, already-redacted string the caller can supply — in
practice the newest compaction summary line or the last assistant message's first line, capped at
600 chars by the caller before it reaches this module. It is optional: with nothing to add, the
state is the user message plus the roster.

A user message longer than the whole budget is classified on its head. That is acceptable
because every answer here is advisory, and the head of a request is where the intent is.

WHICH CANDIDATES TRAVEL is a separate question as soon as the catalogue is bigger than the cap.
`maxCandidates` is 12 per kind, and "the first twelve in discovery order" is an arbitrary
permanent shortlist: with hundreds of installed skills the same dozen would be offered on every
message for the life of the session while the rest of the catalogue stayed unreachable — exactly
when scaling is the thing that matters. The wiring therefore shortlists LOCALLY
(`classification.context.shortlist`: a Jaccard overlap of the candidate line against the message
over plural-folded word sets, plus a bonus when the resource's own name appears in it or when a
name token folds to a message token (so `sessions` matches `session`) — no network call, no
embedding request, tens of microseconds for hundreds of rows) whenever a kind exceeds the cap,
and returns the survivors in the caller's discovery order, so the request's line and option order
is still the caller's.

## 5a. Latency budget (operator requirement, 2026-09-18)

The layer runs once per user message on the critical path before the turn's first token, so
**our own overhead must be under 100 ms and ideally under 50 ms**, excluding the vendor's model
time. This is a design constraint, not an aspiration, and it rules several implementations out.

Rules, each of which has to be provable:

1. **One round trip, total.** The decision call is the only network call this layer makes: no
   credential preflight, no model listing, no usage/billing probe, no warm-up request.
2. **Credential resolution is memoized per service, never per call.** Resolving through
   `AuthStore.get_api_key(...)` walks a multi-step cascade over SQLite with possible OAuth
   refresh (`providers/auth_store.py:1652`); it is resolved once, lazily, kept in-process for
   the session, invalidated once on a 401/403 and re-resolved once — never in a loop. The
   Radient leg passes `read_only=True`, as `providers/radient_credentials.py` does, so a read
   cannot move account routing.
3. **One persistent HTTP client with keep-alive, built at session build.** A fresh TCP + TLS
   handshake per call is 50-150 ms on its own and would consume the entire budget before the
   request is sent. The client OBJECT is also expensive to construct — **tens of milliseconds for the
   first `httpx.AsyncClient` in a process, 3-6 ms each after** (19.4 / 23.0 / 36.0 ms in three quiet
   runs of `scripts/classification_latency_probe.py --clients-only`, 27.0 / 81.3 / 42.0 ms in three
   on a loaded machine, and 19.4 / 4.1 / 4.0 / 3.5 ms measured independently) — all of it
   SSL-context setup, all of it synchronous before the call's first await, so no wait budget can
   reach it. The composition root therefore builds it when it builds the seam
   (`ClassificationService.warm_up`), not on a session's first message. No connection is opened,
   and a session with the layer off still opens no client.
4. **The roster half of the state is serialized once per roster digest**, so a warm turn
   serializes only the user message.
5. **The concurrent gather.** Wiring awaits this layer alongside the existing selection work, so
   the added wall-clock is the difference between the two, not their sum.
6. **The turn waits a bounded time and a late answer is not lost.** The wiring waits
   `values.classification.waitMs` (50 ms) and then stops waiting. The call keeps running in the
   background, and its recommendation is appended to the NEXT user message's knowledge block —
   which is the harness's existing late-host-state channel (the knowledge section is journaled as
   a `[session-state]` update, so the cached prefix is never rewritten). `timeoutMs` stays the
   CALL's deadline, enforced inside the service: the circuit breaker therefore counts the vendor's
   own failures once per call, never the turn's patience. This is what keeps our added wall-clock
   inside the budget while a real vendor answer is much slower than the budget: measured on a
   27-candidate roster, an answer takes ~250 ms median against OpenRouter, and the budget excludes
   that model time by its terms.

   Measured on the real path (`scripts/classification_latency_probe.py`, 27-candidate roster,
   default settings), reported as the DIFFERENCE against the layer being off:

   * an uncached message against a VENDOR THAT DOES NOT ANSWER inside the wait costs **the wait:
     +50.9 to +52.1 ms median over four runs** (ON 52.75-53.80 ms, OFF 1.69-2.73 ms). This is the
     number the budget is about, and it is bounded by `waitMs` rather than by the vendor's ~250 ms
     answer — which is exactly what rule 6 is for;
   * a vendor that answers INSIDE the wait — a cache hit, or a leg that fails at once — costs
     **~0 to +2 ms**: the turn stops waiting the moment it holds an answer. With a dead credential
     the whole steady state reads ~+0.4 ms for that reason, which is why a run must say which arm
     it measured;
   * a session's **first message** costs **+22 to +32 ms** more (four runs here, 26.7-31.1 ms in
     the reviewer's) — one-off setup before the first await, which no wait budget can reach.

   So the steady state is `waitMs` (≈51 ms), not "a few percent of the budget": inside the 100 ms
   ceiling and AT the operator's 50 ms ideal rather than under it, because the wait IS the cost and
   it is the wait the operator asked for. An answer already in hand costs ~nothing, and a session's
   first message pays its few tens of milliseconds once.

   THE FIRST MESSAGE'S COST IS NOT FULLY EXPLAINED, and this section says so rather than
   attributing it: three paired runs of that probe per arm put it at 30.7 ms median without the
   client prewarm and 32.0 ms with it, so the prewarm (which moves a tens-of-milliseconds first
   `AsyncClient` to session build) does not account for it, and `build_state` measures 0.05 ms.
   Recorded as an open item.
7. **Server side.** `POST /v1/decisions` must ride the agent-server's existing Redis `AuthCache`
   (`internal/cache/auth_cache.go`, 5-minute TTL for API-key→identity and billing balances),
   which is why the route sits on `jwtOrAPIKeyBillingMiddleware`. It must not introduce uncached
   per-request work — in particular, price resolution for the decision model must be a cache hit
   rather than triggering an upstream pricing refetch.

Evidence obligations:

- harness: a hermetic test asserting the local path (build state → cache lookup → credential memo
  hit → serialize) is far under budget, a hermetic test asserting the per-message wait is BOUNDED by
  `waitMs` (a seam that hangs costs the turn the budget and nothing more, and its answer is delivered
  by the following message or — while the turn still runs — by that turn's next step), plus
  a measured median and worst-case added wall-clock per user message
  with the layer on versus off, on the real path, reported separately for a cache hit and a cache miss;
- server: a test proving a repeated call performs no second auth-repository lookup, a test proving
  price resolution performs no upstream fetch, and a timed warm-path measurement of the route's own
  handling (excluding upstream inference).

If a future vendor makes the budget unreachable, the correct answer is to keep the feature off by
default and say so — not to exceed the budget silently.

## 6. Security and privacy rails

- **Option text must be harness-owned.** Only the skill/guide description as discovered from the
  local filesystem, the MCP server's own name plus harness-written capability hints
  (`mcp/resources.py:_CAPABILITY_HINTS`), and — for the `project` and `team` kinds — the
  operator's OWN stored metadata (project name/status/description; team `name`, `description`
  summary and roster role names from `list_teams()` metadata, never hydrated brief files),
  which is operator-authored text routed back to the operator's own model. Never
  config-authored or remote-authored prose as an *option description*: that reintroduces the
  prompt-injection surface `mcp/resources.py:10-13` deliberately excludes. Remote text may
  still be part of `state` as untrusted data — the model is judging a request, and the answer
  is only a suggestion.
- The state carries the user's own message, which may contain anything. It goes through the same
  redaction boundary as any other outbound text before it leaves the process; if a caller has
  nothing to redact, it passes the raw text and that is recorded here as a known limit.
- The classifier's answers are **advisory**. Nothing in this layer may gate a capability, change
  an approval tier, or alter a tool's availability. In particular, a `team` recommendation never
  attaches a team: the agent decides whether to call `team(op='attach', name=...)` itself, which
  preserves explicit user instructions such as "do not attach a team" and avoids a background
  task mutating session identity mid-turn.
- No secrets in `state`, ever — including no credential values that may appear inside a request.

## 7. Wiring

Hook: the knowledge block for a user row, built in `session_factory.py` (the same place
`SkillIndex.select` is consulted, lines ~1364-1420), which already freezes per `task_id` +
`compaction_id` — i.e. once per admitted user message. That is exactly the cadence we want, and
reusing it means one classification per user message with no new freeze machinery.

Sequence per user message:

1. build the candidate list — the same discovered skills/guides the router sees, the configured
   MCP server names with their capability hints, the operator's own project rows, the session's
   own tool roster, and (only while the session's team-suggestion probe holds) team metadata rows.
   Team rows are offered only in System 1 team modes on early operator turns when no team has ever
   been attached, the session can self-attach `attach` (conversation-owning across
   TUI/desktop/mobile/relay/headless `exec`/SDK/spawned workstreams/mesh peers: not a
   `task` subagent, side conversation, construction-time confined, disposing, or
   server-owned config-run/Computer Copilot shape, and not excluded by declared
   `tools`/`ops` scope — unattended approval posture alone is NOT an exclusion), and it
   holds the `team` tool; they are read via `list_teams()` metadata off-loop and capped by
   `shortlist`/`select_candidates` per kind. The roster is cached against the
   skill-tree fingerprint (roots plus per-file `(mtime_ns, size)`, ~0.29 ms at 8 roots / 57 skills),
   the projects store's `(count, max(updated_at))`, the tool roster, and the team metadata
   signature plus team-suggestion eligibility, so a skill installed or a project written
   mid-conversation is a candidate on the very next message — after a steer, in the parent session
   and in any child started afterwards. The skill-tree fingerprint is also what RE-OPENS the frozen
   knowledge block — not the projects one: the frozen block is the embedder's selection, and
   projects do not enter it. The block's previous render is parked in `superseded_block` because a
   subagent's block is built synchronously and must not come back empty in the window before the
   next render. An unchanged
   tree costs one stat walk and nothing else. Candidates past `maxCandidates` per kind are chosen
   by `shortlist`, not by discovery order (§5); project rows enter the roster already capped to
   the newest 12 by `updated_at` (§8 of the projects design).
2. `await asyncio.gather(...)` the existing selection and the classification, so the added
   latency is the *difference*, not the sum — and bound the WAIT for the classification by
   `values.classification.waitMs` rather than by its deadline (see §5a rule 6: a call that misses
   the wait keeps running, and its answer is delivered to that same turn's next model step — or, if
   the turn is over, carried to the next user message);
3. render the recommendation block, dropping anything already selected by the router, and append
   it to the knowledge/tail block. A LATE answer is rendered the same way, oldest first, inside the
   same per-message cap, and is delivered exactly once;
4. ~~emit the notice ONCE per user message~~ — **REMOVED 2026-09-18.** The layer used to render
   one line per message (``Suggestion added for this message: <urls>``) and the harness painted it
   through the session's post-turn notice queue, so it landed under the reply rather than in the
   answer's slot. The operator, having seen it there, asked for it gone: *"we shouldn't be emitting
   the suggestions into the visible chat to the user, this is an internal detail and we don't need
   to pollute the interface with it."* The render path is **deleted**, not gated: a
   ``values.classification.notice`` switch that turns a surface that no longer exists on and off
   would be a lie in the settings page, and a live branch behind it is the second way of doing
   things this codebase rejects. The seam is therefore one method (``recommend_resources``);
   ``session_factory``'s ``_emit_classification_notice`` / ``_delivered_view`` / ``_already_announced``
   and the ``notice_sink`` binding are gone with it, and ``Recommendation.late_urls`` — which
   existed only to attribute that sentence — went too. ``values.classification.notice`` is a
   READONLY row in the settings registry's retired section, so a config that set it says so
   instead of looking like a typo.

   What is NOT lost: the spend, the leg and the token counts were duplicated on that line for the
   user and are recorded at INFO (``classification: vendor=… cost=… latency=…``, §5), which the
   guide points at; a user's money belongs in ``/usage``. Delivery is untouched: a block still
   reaches the prompt, exactly once, and a late answer still reaches its own turn's next step or
   the next message (§5a rule 6).

   The history below is kept because it explains the shape the line had, and because two of its
   findings are still live constraints if a line ever comes back:

   - **attribution** was per resource: a prompt that gained a late answer AND its own had no single
     true label, so that one shape tagged each resource (``Suggestion added: skill://a (your
     previous message)``) rather than labelling the union from whichever answer arrived last
     (QA round 4, Q1). **Moot now** — with the line gone there is nothing to attribute, which is
     why ``late_urls`` was removed rather than kept for a future renderer to find stale;
   - **ink** was a recorded exception: ``info`` maps to the theme's ``dim`` (3.77:1 on the light
     theme, under the 4.5:1 AA floor, with 13 of the 16 light builtins under it), and ``note``
     (``muted``, 7.18:1) was the right token — implemented, then WITHDRAWN because
     ``NoticeEvent.kind`` is ``Literal["info", "warning", "error"]``, so a ``note`` kind is
     rejected one hop after delivery is reported, at the session's notice FLUSH
     (``session queued notice failed to emit`` at WARNING, the line dropped, and the repeat
     suppressed — agent review round 2, blocker). **Moot too**, and §12's open item about adding
     ``note`` to the event contract is closed by it: nothing this layer raises is painted any more.
   - **height**: the row count was a function of ``maxRecommendations`` (2 rows at 100 columns with
     the default 3). Also moot; ``maxRecommendations`` now bounds only the block.

Rendered block (this is the whole token cost — target ≤ 6 lines):

```
<resource_recommendations>
These may help with this request — read the ones that actually fit, ignore the rest:
- skill://minerva-platform-deployments
- guide://tunnel
- mcp://hubspot
</resource_recommendations>
```

The two kind-aware token lines: a project renders as
`- project:<name> — <status> · <description>`, because `project:<name>` is a tool token, not a
readable resource — the line has to carry what the project is. A team renders as
`- team:<name> — <summary> (attach with team op='attach' name='<name>' if it fits and the user has not declined a team)`,
because `team:<name>` is likewise not a `read` URL and the model needs the summary plus the
exact optional tool call. Every other kind stays a bare URL. When enabled, `team` is asked in the same
`DecisionRequest` (`recommend_team`, `QUESTION_KIND_ORDER` = `skill, guide, mcp, team, tool, project`)
with a team-specific rubric (only substantial multi-step domain work; `none` for simple Q&A,
casual chat, or when the user asked not to use a team) and drops after `project`/`tool` and before
`mcp`/`guide`/`skill` in `KIND_DROP_ORDER`.

Phrasing rules: advisory ("may help", "ignore the rest"), never imperative, never exclusive, and
never a claim that a resource is authoritative for the turn. A wrong recommendation must cost a
line of context, not a wrong action.

Degradation: if the classifier is disabled, unavailable, timed out or returned nothing, the
block is empty and the prompt is byte-identical to today's. This is asserted by a test.

### Channel accounting (2026-10-14)

The service now emits into the session's existing `classification` channel through
`Session.record_channel_spend`, bound after session construction by
`session_factory.attach_classification_spend`. Both public service methods use
`_call_cascade` → `_metered_decide`: message recommendations, monitor checks,
title-fit checks and the two supplements questions share this accounting point.
No decision is routed through the chat SDK or recorded as an inference request.

One channel record describes one **leg attempt**, not the whole cascade. Its
`units`/`unit` count actual HTTP POST attempts (`calls`), including credential
re-sends inside a leg. This avoids hiding fallback requests behind the winning
vendor's receipt. The counter is task-local because the shared service can answer
concurrent questions. Cache hits, disabled classification and credential-only
resolution produce no records. A service without a bound session sink is a no-op.

A successful `usage.cost` is recorded as reported micro-USD (explicit zero stays
zero), and so is the top-level `cost.amount_usd` the Radient decision route sends
instead — through the one adapter for that object, with its `basis` riding the row
(`quote` -> `estimated`, so a quote is never presented as a charge). Absent from
BOTH sources, cost is **unknown**, never zero. A refused request is `failed` under
the channel ledger's existing unbilled-failure presumption. Timeout/cancellation
and a response lost after sending are `cancelled` with an unknown amount, so their
attempts remain countable and their possible charge is not presented as free.
An unusable 200 is `ok` with an unknown amount because the vendor served it.
Radient figures are `server_reported`; third-party figures are `provider_reported`.
These rows persist/replay through the same journal fold as other channel spend,
and the shared published object supplies TUI, desktop and phone usage surfaces.

This is observation, **not budget admission**: it does not enforce a spend cap or
recover historical classifications made before this emitter existed. Nor does a
cancelled row assert that the vendor charged; it states that no charge is known.
No new await or network hop is added to the turn's `waitMs` path.

## 8. Configuration keys

All under `values.classification` (`Section` scoped to new sessions, since the service is built
per session). The settings-page keys each have an entry in `_consumer_defaults()` in
`tests/unit/test_settings_io.py`; `teamAutoAttach` and `teamAutoAttachTimeoutMs` are wiring-owned
config-file keys read in `_attach_classification` (no `/settings` UI row, so no new i18n strings)
with the timeout default pinned by `DEFAULT_CLASSIFICATION_TEAM_AUTO_ATTACH_TIMEOUT_MS` in `session_factory.py`:

| key | kind | default | meaning |
| --- | --- | --- | --- |
| `auto` | bool | `true` | master switch; off means the prompt is unchanged (and nothing is imported) |
| `vendor` | choice | `auto` | `auto` \| `radient` \| `typesafe` \| `openrouter` (pins one leg) |
| `model` | text | `""` | override the vendor's model id |
| `timeoutMs` | int | `1500` | per-call deadline (the vendor's budget, and the breaker's clock) |
| `waitMs` | int | `50` | how long a TURN waits for an answer; a slower one is delivered to that turn's next step, or — once the turn has ended — to the next message (§5a rule 6) |
| `maxStateChars` | int | `6000` | hard cap on the serialized state |
| `maxCandidates` | int | `12` | candidates sent per kind, chosen by local relevance when the catalogue is larger (`team` rows additionally capped at 6 after shortlist) |
| `maxRecommendations` | int | `3` | recommendations injected per message |
| `teamAutoAttach` | bool | unset | primary-led selection; `true` opts into System 1 pre-call auto-attach, `false` into advisory lines only |
| `teamAutoAttachTimeoutMs` | int | `1000` | max pre-model-call wait for opening auto-attach inside the gather, clamped `0`..`10000` and bounded by classification `timeoutMs` (negative integers clamp to `0`; `0` disables auto-attach → advisory mode); the window is admission-anchored AND re-anchored at the vendor phase's actual start (a cold credential probe + roster build can spend the admission-anchored window before the vendor POST begins — the same boundary the vendor POST's own `timeoutMs` is refreshed at), bounded by preflight (`timeoutMs` from admission) + this window; a shielded timeout never cancels the classification call, while turn abort (`session.abort()`) ends the wait and cancels the in-flight call |

By default, one short instruction lets an eligible primary model investigate the target
(including attachments), list only as needed, and attach a clear match before implementation.
No `team` rows, `tool://team` or `recommend_team` question go to System 1. No extended wait
is armed. The existing scoped `team` tool remains the only agent mutation path.
`teamAutoAttachTimeoutMs: 0` selects advisory mode even when `teamAutoAttach` is unset.

Opt-in `teamAutoAttach: true` never runs a background watcher and never attaches mid-stream. The opening
classification leg inside `_select_knowledge_block`'s `asyncio.gather` builds its request
once and arms auto-attach only if that request carries ≥1 `team` candidate (an empty
`teams/` registry never arms and pays stock `waitMs`). When armed, it waits up to
`min(max(waitMs, teamAutoAttachTimeoutMs), _classification_deadline_s(classifier))`
(fast answers return immediately) — anchored at admission and re-anchored at the
vendor phase's start when preflight spent the admission-anchored window, so a cold
`lop exec`/agent-workstream session is not starved of its auto-attach before model
call #1 — raced against the run's `AbortSignal` via
`hooks.team_auto_attach_abort_signal`: `session.abort()` (TUI Esc/Stop) cancels the
classification call, prunes `classification_outstanding` and returns `None` immediately
(without raising `CancelledError` into `Session.prompt`), while an outer task cancel
(`prompt_task.cancel()`) cancels and re-raises `CancelledError`. On an in-budget answer it calls
`Session._auto_attach_team_from_classification` synchronously on the loop on an in-budget
non-skipped team pick (re-checking turn lock/`_operator_turn_open`, not disposed/aborted,
`_steering_queue` empty, `_team_suggestions_eligible()`, no assistant message yet, and
matching latest user query), and returns before `_make_system_blocks_provider` snapshots
`goal_state.team_brief` — so `<team>` is in model call #1's own `request.system_blocks` and
partial failures roll back via `attach_team(None)` with `_team_ever_attached = True`. The
attempt is bounded to once per task within the early eligibility window.
`team:` advisory lines are omitted only when `_is_recommendation_eligible` finds
`team_suggestions_eligible()` false (e.g. a team IS attached) — never stripped by the static
`teamAutoAttach` flag — so budget misses, declined attaches, late harvests, and the
Vertex-hints detached route all still render `team:` lines while unteamed and eligible.

`values.effort.auto` is the precedent for the SHAPE (`model/effort_classifier.py:17-23`); its
"off, because an upgrade must never silently change behaviour or spend" rule was followed until
2026-09-18, when `auto` flipped to ON. The three measurements that replaced the analogy: the spend
is bounded (~1 091 tokens ≈ $0.00003 per user message at catalogue scale, measured on the Radient
route), the latency is off the turn's critical path (the turn waits `waitMs`; a slower answer is
delivered to that turn's next step, or to the next message if the turn has ended), and the failure
mode is a line of context rather than a wrong action. An
explicit `auto: false` remains the byte-identical, no-import path.

`notice` is GONE from this table: it gated the transcript line that was deleted outright (§7 step
4), so the key is a READONLY row in the settings registry's retired section — visible enough that a
config which set it learns it is inert, and gone from the live keys. There is no ``DEFAULT_NOTICE``
constant to pin any more, and ``_consumer_defaults()`` carries the retirement reason instead.

## 9. Provider login for Jev (API key only)

TypeSafe is API-key-only today — there is no OAuth flow to implement. The mechanism is the
existing paste-a-key path (`create_api_key_login`, as `radient-key` uses,
`providers/registry.py:499-509`).

Add one provider row:

```python
ProviderDefinition(
    id="typesafe",
    search_aliases=("jev", "typesafe-jev"),
    name="TypeSafe (Jev)",
    env_keys=("TYPESAFE_API_KEY", "JEV_API_KEY"),
    login=create_api_key_login("TypeSafe", "https://typesafe.ai/", "Paste the API key from the TypeSafe console."),
    base_url="https://api.typesafe.ai/v1",
    decision_only=True,
)
```

`decision_only=True` is a **new field** on `ProviderDefinition`, and the point of it is that Jev
must never be offered as a chat model: it rejects `chat/completions` outright on every host we
reach it through, so a user who picked it in `/model` would get a broken session, and the
fallback chain must never route a turn onto it. Honoured in: model discovery and listing, the
`/model` catalogue ranking, session model resolution, the failover chain, the desktop pick
boundary and the login planner (a decision-only provider stores its credential and never adopts
itself as the hosting). Each of those needs a test that names this provider and asserts it is
absent.

The LIVE switch is the one door with no artefact in front of it — `/model <provider>/<id>` and the
wire's `set_model` op both build a spec for a RUNNING session, and `ProviderController.provider`
answers for `typesafe` (it is a shipped definition with a shipped login), so the unknown-provider
gate waves it through. `build_model_spec` therefore refuses a decision-only provider itself, which
is the one chokepoint all three live surfaces call: the typed `/model`, the viewer's routed
`/model`, and `ServingHandle.set_model_effort`.

## 10. Radient server route (`radient-ml/agent-server`)

New route beside the `tools/*` group, same middleware chain as the rest of `/v1`:

- `POST /v1/decisions` — request and response are a passthrough of TypeSafe's shape (§3), with
  `model` optional (defaults to the configured decision model) and an added `provider` field in
  the response.
- Upstream: `TYPESAFE_BASE_URL` (default `https://api.typesafe.ai/v1/systemone`) with
  `RADIENT_TYPESAFE_API_KEY` (falling back to `TYPESAFE_API_KEY`). Absent key ⇒ `503` with a
  clear message, not a 500.
- Billing: an input-token charge at the configured price for the model, recorded through the
  same usage path the other routes use, with **output tokens zero**. A call that fails upstream
  bills nothing.
- Errors: client errors from upstream (`422`) pass through with the body; `429`/`529` pass
  through with `Retry-After` when upstream sends one; any other upstream failure becomes `502`.
- It must **not** appear in `/v1/models` as a chat model (or must carry an explicit non-chat
  kind if the schema gains one) — otherwise a proxied Jev id is offered to clients that will
  400 on the chat path.

## 11. Evidence this change must produce

1. Unit tests for the package: cascade order and fallback, credential resolution per leg,
   context budgeting (each truncation rung, including a message larger than the cap), cache hit,
   circuit breaker open/close, and every `skipped` reason.
2. A wiring test proving the prompt is byte-identical to today's when the layer is off, and that
   the recommendation block is additive and deduped when on.
3. A test proving `typesafe`/`decision_only` is absent from the model list and cannot be
   selected as a session model.
4. An isolated end-to-end run against the real vendor (OpenRouter dev key is available) proving:
   the block is injected for a request that matches a known skill, the correct skill is in it,
   the recorded cost, and the added latency versus `values.classification.auto=false`.
5. The Radient route's own Go tests (success, upstream 429, missing key, input-only billing).
6. Cost arithmetic: measured per-message cost × a realistic session length, stated as a number
   in the PR.
7. Latency evidence per §5a: the hermetic overhead assertion, the measured added wall-clock per
   user message (median and worst case), and on the server the cache-hit proof plus the warm-path
   timing.
8. **Scale, freshness and the credential ladder** (2026-09-18): the per-request accounting at a
   537-resource roster (§5), a roster larger than the cap shortlisting by relevance, a skill
   installed mid-session becoming a candidate without a restart, the frozen block re-opening on the
   same signal, and the credential order — the login row preferred when both credentials exist, a
   refused row that does not rotate falling back to the legacy key, and every tier walked at most
   once.

## 12. Open questions, recorded rather than guessed

- **What the first message of a session pays** (round 3): +22 to +32 ms of our own time, measured,
  and NOT explained by the pieces we can name — not the client construction (the prewarm did not
  move it), not `build_state` (0.05 ms), not the roster (0.04 ms once per session). It is bounded
  and paid once, so it is not a blocker, but a reader planning from the budget deserves the honest
  figure rather than a mechanism. Next step would be a sampling profile of that single call.

- **The roster duplicate is real, and removing it is a quality decision rather than a byte
  diet** (measured 2026-09-18 on v0.59.0, operator's own 38-candidate roster as the state builder
  caps it to 32). `state.candidates` carries the ladder-trimmed candidate lines and each question's
  `criteria` carry the same descriptions untrimmed, so the roster is sent twice: 3,334 characters
  of roster text are duplicated inside a 15,934-character body (3,564 wire characters, JSON
  scaffolding included), i.e. **911 input tokens and $0.000038 of every call — 21.5%**, and input
  is the whole bill at this vendor's pricing. Dropping `state.candidates` (the criteria ARE the
  rubric) was measured on a fixed eight-message set with six real calls per leg: the cost fell by
  exactly 21.5% on every message, and the recommended set held on 5 of 8 — `mcp://notion` on the
  data-agent message was picked 6/6 with the second copy and 0/6 without it, and the Pergamon
  message's second pick flipped from `mcp://hubspot` (6/6) to `guide://agents` (6/6). The duplicate
  is therefore NOT inert: the extra copy acts as a prior that raises the pick rate of the MCP
  servers, so it is a rubric input rather than a second copy of one. Left in place; revisit as a
  deliberate answer-quality decision, not as a cost tweak. (For the record, the obvious
  "fix the contradiction" variant — sending the state's copy untrimmed so the two agree — is worse
  on both counts: 5,862 input tokens per call, and it moves the answers on 3 of the 8 over two calls
  per leg, so that variant was not carried further than the second round.)

- Whether the recommendation should be allowed to *remove* an embedder-selected resource when
  its confidence is high. Today: no — additive only. Revisit with data.
- Whether a second question ("is one of these actually needed at all?" as a `noul`) earns its
  tokens. The renderer already says "ignore the rest", so it is not required for safety.
- ~~The right default for `values.classification.auto`~~ **RESOLVED 2026-09-18: ON**, with the
  cost, latency and blast-radius measurements the note asked for (§5, §5a, §8). What it leaves
  open: the embedder's own `<skills>` selection is still a startup snapshot — re-embedding a whole
  matrix mid-session is not affordable on a message path — so a brand-new skill is REACHABLE (the
  classifier offers it, and `skill://` resolves it through the miss-path rescan) but does not
  appear in the embedder's top-k until the session restarts.
- ~~**The notice line's ink on light themes** (design review round 1, D1)~~ **CLOSED 2026-09-18: the
  line is deleted.** It measured 3.77:1 on the light theme (`info` → `dim`, under AA), and the fix
  would have been `note` (`muted`, 7.18:1) plus `note` added to ``NoticeEvent.kind``, the server's
  kind allowlists and the session's annotations. The operator asked for the line out of the chat
  entirely, so the cross-surface change is not owed any more — §7 step 4 records the removal and
  keeps the measurement for anyone who re-adds a surface of this kind. If it comes back, this
  finding comes back with it.
- §5's `context` half is UNBUILT on the caller side: the contract suggests "the newest compaction
  summary line or the last assistant message's first line", and the wiring always passes
  `context=None` (argued in `session_factory._RecommendationRequest`). Benign for an advisory
  layer — the model sees the message, the roster and no transcript — but it is a deviation, and
  the next slice should know the caller-side half is missing rather than assume it works.
