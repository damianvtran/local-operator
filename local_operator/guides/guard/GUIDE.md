---
name: guard
description: "Radient Guard for Team orgs: check org enablement, inspect/propose sharing scope, guide users through approval, draft reports, and open admin insights."
requires: radient-team
---

# Radient Guard: setup, sharing scope, reports & insights

Radient Guard lets a Radient Team member share zero-content work-session
telemetry (guardrail verdicts, task timing, review cycles, and structured span
traces — never prompts, files, or command output) with their organization, and
send deliberate one-shot reports. Every session stays **Unshared** by default
unless it matches the member's configured work scope, and a local zero-egress
check runs before any work session is shared.

## 1. Checking & enabling Guard

When the user asks to enable Guard, asks why Guard isn't showing up, or says an
admin just turned Guard on in Console:

1. Call `guard(action="check")` to refresh org offers immediately (non-Team
   accounts never make network calls).
2. Read the returned state:
   - **No org enabled yet:** tell the user an org admin must turn on Radient
     Guard in Radient Console, then run `guard(action="check")` again.
   - **`waiting` (consent pending):** tell the user to review and approve (or
     decline) Guard consent in the **Desktop Guard popup / Settings → Radient
     Guard** or **`/guard`** in TUI. You cannot approve Guard consent on their
     behalf; mention it once and continue helping.
   - **`sharing` / `sharing_pending`:** Guard is active on this computer; inspect
     the returned `work_scope` and help configure which teams/agents share.

## 2. Inspecting & proposing sharing-scope settings

Call `guard(action="status")` to see each org's state, current sharing scope,
and available team/agent IDs:

- `team_scope_mode`: `none` | `selected` (with `selected_team_ids`) |
  `all_org_teams` | `all_teams`
- `agent_scope_mode`: `none` | `selected` (with `selected_agent_ids`) | `all`
- `include_chief_of_staff`: `true` | `false` (Chief of Staff / Aida)
- `paused`: `true` (pause sharing) | `false` (resume sharing)

When the user asks you to change what is shared (e.g., *"share all my teams"*,
*"only share lopdev and my researcher agent"*, *"include Chief of Staff"*,
*"pause Guard"*):

```
guard(
  action="propose_settings",
  tenant="<tenant_id>",
  team_scope_mode="selected",
  selected_team_ids=["<team_id>"],
  agent_scope_mode="none",
  include_chief_of_staff=false
)
```

`propose_settings` **never silently mutates settings**. If Guard consent is not
active yet, it refreshes offers and tells you to have the user approve consent
first. When Guard is active, it files a signed `guard_work_scope` approval card
and returns its `approval_id` and factual summary. Tell the user clearly what
was proposed and ask them to approve or deny the card in Desktop Approvals /
Guard settings.

## 3. Direct user self-service paths

Always mention the direct options when helpful — `/guard` and mutating
`lop guard settings` refuse when run from an agent shell:

- **Desktop:** Settings → Radient Guard (consent, granular team/agent/Chief of
  Staff scope, pause/resume, stop sharing, session finish/keep-private).
- **TUI:** `/guard` (consent & status) and `/guard work` (granular work scope,
  pause/resume, deliberate one-shot reports, `/guard work private`,
  `/guard work finish`).
- **CLI (from the user's own terminal):** `lop guard status`, `lop guard check`,
  and `lop guard settings --tenant <id> [--team-scope ...] [--teams ...]
  [--agent-scope ...] [--agents ...] [--chief-of-staff on|off] [--pause|--resume]`.

## 4. Work-session lifecycle, reports & admin insights

- **Sessions:** Fresh sessions started under an eligible team, standalone agent,
  or Chief of Staff auto-bind to the matching org; batch `lop exec` runs
  auto-finish after the local zero-egress check. Unshared, temporary, and
  private (`/guard work private`) sessions are never shared.
- **One-shot report drafts:** When you notice an exposed credential
  (`credential_exposure`) or an over-blocking guardrail (`excessive_guardrail`)
  in a bound work session, call `guard(action="report_draft", kind=...)` with
  only the closed `kind` — **never** include a secret value, path, or detail
  anywhere in the report, memory, or commit. Tell the user to send or discard
  the draft in `/guard` (and rotate any exposed credential).
- **Admin insights:** Org owners and admins can call `guard(action="open_insights")`
  to mint a short-lived Console handoff URL (`/guard/open/<receipt>`). Never
  invent or estimate Guard figures.
