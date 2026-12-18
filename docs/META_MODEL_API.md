# Meta Model API (pay-as-you-go)

`lop login meta` (or `/login meta` in the app) stores a **Meta Model API** key:
the official, pay-as-you-go API at `https://api.meta.ai/v1`, billed per token
to your Meta Model API team. lop also reads `META_API_KEY` (the variable Meta's
own Muse Code reads for a Model API key) and `MODEL_API_KEY` (the name Meta's
Model API docs export), in that order. Because `MODEL_API_KEY` is a generic
name, lop uses it only when the value is in Meta's key format (`LLM_…`), whether
it is exported or stored with `lop credential`. Another vendor's key left under
that name is never sent to Meta and does not make `meta` count as configured,
so the desktop and phone model lists do not offer Meta models for it.
`lop login-status` never lists it as a `meta` key: an exported one does not
appear at all, and a stored one appears only by name, as the generic
`secret store  MODEL_API_KEY=<set>` row every stored key gets.
`META_API_KEY` is always used as given. Create a key on the
[API keys](https://dev.meta.ai/api-keys) page.

Models offered (Standard mode): `muse-ember-1.1`, `muse-ember-1.0`,
`muse-spark-1.3`, `muse-spark-1.2`, `muse-spark-1.1`, `muse-wonder-1.0`. Pick
one with `/model`, or qualify it in config as `meta/muse-ember-1.1`. A new
point release that `GET /v1/models` lists is offered with its family's limits
and is priced from the models.dev catalogue; it is never given a borrowed price.

## Two Meta providers, never one credential

| | `meta` (this page) | `meta-muse` ([page](META_MUSE.md)) |
| --- | --- | --- |
| Product | Meta Model API, official | Muse Code subscription, unofficial |
| Key | `LLM_<id>_<secret>` from the dashboard | `LLM|…`, minted by device sign-in |
| Billing | per token, list price | flat subscription; per-request receipt required |
| Env keys | `META_API_KEY`, `MODEL_API_KEY` (only `LLM_…` values) | none |

Both talk to the same host, so the separation is enforced in lop, in both
directions:

- `meta` refuses a Muse Code subscription key (`LLM|…`) before any request is
  sent: at `lop login meta`, at the desktop's key check, and on the wire. The
  error says to use `/login meta-muse`.
- `meta-muse` keeps refusing anything that is not an `LLM|` key, and keeps its
  "no PAYG fallback" receipt gate.
- The two never share a credential row, an env key or a client, and neither is
  an implicit fallback for the other. Only a fallback chain you write yourself
  (`retry.fallbackChains`) can name both.
- Encrypted reasoning produced on one route is never replayed to the other: the
  replay is scoped to provider, endpoint, model and credential.

Any other key spelling is sent as-is; Meta's own `401` is the verdict.

## Stateless by default (Zero Data Retention)

Meta enables [Zero Data Retention](https://dev.meta.ai/help/policies-and-privacy/zero-data-retention)
per team on request. A ZDR team accepts only stateless requests: on Responses,
`store` unset or `false`, no `previous_response_id`, no background requests, no
file uploads, and multi-turn reasoning carried by replaying encrypted reasoning.

That is the only shape lop sends on this provider, ZDR or not. Every request
carries `store: false` and `include: ["reasoning.encrypted_content"]`, the
encrypted reasoning items from earlier turns ride the next request's `input`,
and lop never sends `previous_response_id`, `background`, file uploads or
`prompt_cache_retention`. Whether your team has ZDR is shown on its
[Settings](https://dev.meta.ai/platform/settings) page; lop does not check it.

Other wire rules shared with `meta-muse` (`local_operator/providers/meta_responses.py`):
function tools only, with automatic selection (`tool_choice` is never sent;
"no tools" is sent by omitting tools); tool names outside `[A-Za-z0-9_]{1,64}`
get a stable alias on the way out and are restored on the way back.

Contributor-mode ids (`*-contributor`) are not offered and are refused if typed
by hand: they let Meta train on your prompts and responses.

## Prompt caching

Meta's prompt cache is keyed. lop sends one stable `prompt_cache_key` per
session lineage (an opaque UUIDv5 digest, never the local session name), so a
growing conversation reuses its prefix across turns and restarts. Cached tokens
(`input_tokens_details.cached_tokens`) are a subset of input tokens and are
billed at the cached-input rate; there is no cache-write premium.

## Pricing

Standard-mode list prices per 1M tokens, from
<https://dev.meta.ai/docs/pricing-rate-limits> (read 2026-12-09):

| Model | Input | Cached input | Output |
| --- | --- | --- | --- |
| `muse-ember-1.1` | $0.07 | $0.002 | $0.35 |
| `muse-ember-1.0` (≤200K input tokens) | $0.10 | $0.004 | $0.50 |
| `muse-ember-1.0` (>200K: whole request) | $0.30 | $0.012 | $1.50 |
| `muse-spark-1.3` / `1.2` / `1.1` | $1.25 | $0.15 | $4.25 |
| `muse-wonder-1.0` | $4.00 | $0.20 | $20.00 |

`muse-ember-1.1` is free on Model API from 2026-12-08 until 2026-12-15 23:59 PT.
lop shows the **list** price throughout: a promotional `$0` baked into a build
would keep under-reporting spend after the promotion ends. Web search grounding
($2.50 per 1,000 queries) is not modelled; lop sends no `web_search` tool here.

The billing page is the team's [Billing](https://dev.meta.ai/billing) page:
charges accrue per token and are charged to the card on file at a payment
threshold and on the 1st of each month.

## Rate limits and quota

Limits apply **per team, per model**, shared by every key on the team; for
example `muse-ember-1.1` is limited to 150 requests and 3,000,000 tokens per
minute. A `429` carries `Retry-After`; lop carries that wait into its usual
retry-or-fail-over decision, and because a `429` or a `5xx` is never treated as
final on this provider, a fallback chain you configured (for example
`meta` → `deepseek`) takes over.

Meta publishes **no quota or balance endpoint**, so `/usage` has nothing to
show for this provider and lop never spends inference to probe one. Successful
responses carry `x-ratelimit-limit-requests`, `x-ratelimit-remaining-requests`,
`x-ratelimit-limit-tokens` and `x-ratelimit-remaining-tokens`; lop reads them
passively from responses it already received and logs them at debug level
(`meta rate-limit headers: …`). They are not persisted or shown in `/usage`.
Team usage is on the [Usage](https://dev.meta.ai/usage) page.

## Errors

Meta error bodies are never shown or logged: only the HTTP status and an
allowlisted set of protocol identifiers (`type`, `code`, `param`) survive.
`401`/`403` ask you to check the key; `429` names the team rate limit;
a context-window overflow asks you to shorten the conversation; other `4xx`
say not to retry unchanged.
