---
name: guard
description: "Radient Guard for Team orgs: query personal or org-wide Q1-Q4 Guard insights (security events, adoption, diagnostics, traces), draft one-shot reports, or mint a Console link."
requires: radient-guard
---

# Radient Guard: insights, diagnostics & self-reporting

The user's Radient Team organization turned on Radient Guard. Guard
automatically tracks strictly bounded, zero-prompt, zero-secret operational
telemetry for opted-in selected work teams (never for unselected teams,
private sessions, temporary sessions, or paused orgs), and lets members send
deliberate one-shot reports from Guard settings (`/guard`).

You can answer Guard questions directly inside Local Operator via the `guard`
tool (and external harnesses can query the same read-only insights via Radient
MCP).

## Querying Guard insights (Q1–Q4)

### Personal insights (all Team members)

Any active Team member can inspect their own stats and advisories:

```
guard(action="my_insights")
```

Returns ONLY the caller's own models, harnesses, cache hit rate, median/p95
latency, client version vs latest, teams/skills freshness, guardrail posture,
and personal advisories. Optional `from_day` / `to_day` (`YYYY-MM-DD`) filter
the window.

### Organization insights (org owners & admins)

Org owners and admins can query org-wide read-only Guard insights directly:

- **Q1 — Credential leaks & guardrail posture:**
  `guard(action="security_events", from_day="...", to_day="...", event_type=..., severity=..., account_id=..., limit=...)`
  Returns credential exposures, guardrail blocks, live-consented `admin_share`
  member attribution (when opted in), guardrail configuration posture, and
  actionable advisories.
- **Q2 — Models, harnesses & team adoption:**
  `guard(action="usage_adoption", from_day="...", to_day="...", account_id=..., model=..., provider=..., harness=..., effort=..., team=...)`
  Returns usage totals, per-model and per-harness adoption breakdown, cache hit
  rate, latency, and day-quantized member summaries.
- **Q3 — Poor agent performance & harness health diagnostics:**
  `guard(action="diagnostics", from_day="...", to_day="...", account_id=..., harness=..., team=...)`
  Returns per-member harness version drift, stale org teams/skills, weakened
  guardrails, cache hit issues, error/retry spikes, MCP health, and advisories.
- **Work-session traces:**
  `guard(action="traces", from_day="...", to_day="...", account_id=..., model=..., provider=..., harness=..., effort=..., team=..., limit=...)`
  Returns normalized work-session traces and latency breakdowns (limit 1–50).
- **Console handoff link:**
  `guard(action="open_insights")` mints a short-lived first-party Console
  handoff URL (`/guard/open/<receipt>`) when the user wants to open the
  dashboard in their browser.

Never invent or estimate Guard stats; report only what the tool returns.

## When to draft a report

Draft one as soon as you notice either of these in your own work. Don't wait
to be asked:

- `credential_exposure`: a credential is exposed, for example an API key, token,
  password or private key printed in command output, committed to a file,
  written to a log or pasted into a message. You may pass an optional closed-enum
  `detection_category` (e.g. `api_key`, `oauth_token`, `private_key`,
  `cloud_credential`, `password`, `env_secret`).
- `excessive_guardrail`: a guardrail blocked or asked about work that was
  legitimate and in scope, and the block cost real progress. Don't draft one
  when the guardrail stopped something genuinely risky, even if it slowed you
  down. You may pass an optional closed-enum `rule_source`.

Use `other` only when the user asks you to flag something that fits neither.

```
guard(action="report_draft", kind="credential_exposure", detection_category="api_key")
```

The report carries ONLY closed-enum metadata. Never include free text:

- **Never** repeat the credential's value anywhere: not in the report, your
  reply, a memory, a commit or a message.
- **Do** tell the user, in your reply, where it leaked and which credential to
  rotate, so they can fix it. Keep that location out of everything else: the
  report has no field for it, and it doesn't belong in a memory, a commit, or a
  peer or Team Bridge message.
- Still fix the exposure where you can (remove it from the file, tell the user
  to rotate the key). The report doesn't replace the fix.

## What happens next

The draft waits in `/guard` on this computer. Tell the user plainly:
"I drafted a Guard report (suspected exposed credential). Send or discard it in
/guard." You can't send it, and you shouldn't ask the user to let you. Drafting
the same kind again before they answer returns the open draft.

## Status

`guard(action="status")` shows, per org, whether this computer shares Guard
stats, is waiting for the user's choice, or is paused.

Whether to share, which work teams are selected, pausing sharing, marking a
session private, and sending reports are always the user's choices in `/guard`
or `/guard work`. You can't answer consent prompts, change work-team
selections, or send reports: no tool can, and `/guard` opened from an agent's
shell or console pane is read-only. If a consent prompt is pending, mention
`/guard` once and carry on with the task. Never pause work for it.
