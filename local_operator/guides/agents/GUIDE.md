---
name: agents
description: "Use Local Operator agent profiles, roles, subagents and Agent Hub pull/push/update: create, select, delegate, choose a collaboration mode."
---

# Agent profiles and subagents

Local Operator has two different mechanisms. Do not treat them as interchangeable.

## Persistent registered agents

A registered agent is a durable profile under the Local Operator configuration root. It can carry a provider/model, sampling settings, description, tags, categories, working directory, and persisted state.

List profiles only when a task may benefit from an existing specialist or the user asks about agents:

```bash
local-operator agents list
local-operator agents list --page 2 --perpage 10
```

Do not list the registry at every session start. Local Operator semantically compares the first task with descriptions, tags, and categories locally; when a profile may fit, it exposes this guide as a short hint without injecting the registry contents. The hint is a boolean over metadata: it never names a role, and its index is built at session start, so a role created mid-session is findable with `agent list` but only reaches the hint in the next session.

Create a profile:

```bash
local-operator agents create research
```

Start an interactive session with it, or send it one headless task:

```bash
local-operator --agent research
local-operator exec "Review this evidence and return the supported findings" --agent research
```

`--agent NAME` creates a missing profile automatically, but explicit `agents create` is clearer when setup is intentional. `exec --agent-id ID` selects an exact existing profile and fails on a missing ID.

A registered profile is not automatically a live peer in the current process. Interact by starting a session or an `exec` run with that profile. Do not imply that a message was delivered to another live agent unless a tool actually reports delivery.

## Ephemeral task subagents

Use the `task` tool when the current job contains an independent, well-bounded slice that can run concurrently or needs isolated context. A task subagent:

- inherits the parent model and reasoning effort, working directory, approval gate, and compaction budget. `effort` picks an operator-configured model TIER, not a reasoning level you choose: the tier names the child's model, and the operator may also give it a reasoning effort (`subagents.models.hi: {model: provider/model, effort: xhigh}`) that the child then runs at. Who may choose a tier is the OPERATOR's decision, not yours. `subagents.model_choice` decides that, and its default is `operator`: no tier is advertised to you and asking for one is refused — omit the field. `model="inherit"` can still bypass a role pin; exact `model="provider/id"` needs the model-choice arm. The way back is theirs to take (set `subagents.model_choice=model` in `/settings`, or `lop config edit subagents.model_choice model`); only then may `effort` name a tier they configured under `subagents.models`, and the `task` schema then lists exactly those. (An operator who wants one role on a stronger model does not need to hand you the picker at all: a role's own profile carries its `effort` pin, and the desktop profile editor writes it.)
- receives only the prompt passed to `task`; include every requirement and expected output
- reports through the parent session's jobs/events — the launch RESULT names the
  model each child will run on (`on <provider/model>`, or `on this session's model
  (<provider/model>)` when it inherits), and `wait`/`jobs` repeat it, so a
  delegated slice's model never has to be inferred
- has its model decided when it starts or resumes. A pinned child (an `effort` tier, or a role's own pin) re-resolves its tier from current config. An inheriting child takes the model of the nearest ancestor that decides one: a parent that is still running gives its current model; a parent that has finished gives its own pin if it had one, and otherwise the choice passes up to ITS parent; your session gives its current model. So a worker of a manager pinned to a cheaper tier resumes on that tier, not on your model, while a worker of an unpinned manager follows your own `/model` switch. `hub op='resume'` therefore does NOT bring a child back on the model it ran on before. The resume receipt names the model the same way the launch result does (`on its parent's model (<provider/model>)` when an ancestor decided it), and adds `(its previous run was on <provider/model>)` when it changed. If a nested child's lineage can no longer be read (an ancestor's record is gone, or was saved by an older version and shows no pin), it keeps its previous model; if it never recorded one, it runs on your session's model. The receipt says which, e.g. `on <provider/model> (its parent's model could not be found; kept its previous model)`. Switching a parent's model — its own `/model`, or a switch sent from the phone or `lop attach` — does not change children already running; move a running one in place with `hub op='set_model'` (`model='inherit'` or `provider/id`, optional `effort` level, `cascade=true` for its running subtree) — it applies at the child's next model call, keeps its job id, subagents and tabs, and re-probes a recovered primary. `effort` is a reasoning level (`auto`, `low`…`max`, clamped to the model) or a `lo|med|hi` tier, which picks the tier's model as in `task` (needs `subagents.model_choice: model`). A tier or model switch survives a resume; a reasoning level does not — the resume re-decides it from the role or tier. A role-pinned child keeps its pin (and is re-probed onto it) unless the top session names it directly — do that only when the operator asks: the pin is theirs. Reviewers and subagents inherit the session model by default (or with `model="inherit"`) — independence comes from a separate fresh agent context, not a different model; never pin or switch reviewer/subagent models for model diversity or shared blind spots unless the operator explicitly asks. `hub list` and `jobs` show the model each child is served by now (`pinned X, ran on Y`, or `on Y (primary X)` for an inheriting child that fell back).
- may itself delegate **if and only if its role allows the `task` tool**. A `manager` keeps `task` at any depth, so a manager's child is a manager too; a role that does not delegate (a `reviewer`, a `coder`, a `scout`) is never handed it and must do the work itself. A subagent launched with no role inherits its parent's allowance. When a child does delegate, its own children are listed in its page — in the TUI the roster re-scopes to them and you walk back up with `p`/`Esc`; the desktop UI walks the same tree with its back control and breadcrumbs.
- is ephemeral; it does not become a registered profile or keep durable specialist state
- Check actual target session/job state before handing off. A `hub op='send'`
  queue receipt is not running work: completed/paused/failed sessions need
  explicit `hub op='resume'` on their latest job ID and existing history, with
  the work message. Never infer execution from delivery or spawn a duplicate actor.

### Per-run model overrides

Use `task(display_name="Check upload flow", prompt="…", agent="designer", model="inherit")` to
keep the role but bypass its model pin. Batch items accept the same `model`.
Omission keeps existing role/tier defaults; it is **not** explicit inheritance.
Leave unused optional fields absent. `effort` changes the model tier; reasoning changes only with the effort the operator configured on that tier.

`model="provider/model-id"` chooses an exact per-run model when
`subagents.model_choice=model`; catalogue and usable credentials are checked before
launch. `model="inherit"` is also available in operator mode because it uses only
the parent's already-selected model. Never combine explicit `model` and `effort`.

`hub(op="resume", to=["job-id"], message="continue", model="inherit")` replaces a
stopped child's pin for that continuation; an exact model pins it instead. With no
override, resume replays its saved selector, including after restart. Inheritance
tracks the real parent/ancestor's current model; exact picks stay pinned. Neither
form edits profiles or config. Receipts name the actual model and selection source.

If the account does not have the starter, first call
`agent(op="install", name="architect", scope="global")` and approve the install
when asked. Then call `agent(op="update", name="architect", scope="global",
suggested_model="provider/model-id", suggested_effort="high")` and approve the
model/depth change on an attached surface. Update preserves an existing row's
scope; `scope="global"` does not move a conversation-only install into the account.

Reasoning uses levels like `high` or `auto`, not the shared `lo`/`med`/`hi` tiers.
Omit fields that should stay as-is; set either to `"inherit"` to clear that field.
Desktop profile reads can show these values; use `agent` to write them and its
receipt's `backup_id` to request a revert in the same conversation. Suggestions
don't change standalone chat, publish with instructions, or travel in a mesh definition.

A role with `effort="default"` always inherits. Otherwise a per-run model or
explicit inherit, then a per-run or roster tier, takes precedence. Without
one of those choices, an eligible role suggestion wins over the role's shared
tier and ordinary inheritance. A roster reasoning override can set just depth;
the suggestion's own depth never applies to a different model. The receipt
explains why an ineligible suggestion was skipped. If no suggestion qualifies
before dispatch, the role uses its ordinary tier or inherited model. Once a
request is sent, the existing pinned model retry and configured fallback
policies apply; the role's tier is not added as a fallback.

An attached team can keep using its last authorized preference, but only acquires
a new suggestion provider on a local `/team` attach. Reattach after adding a
suggestion or changing provider. Moving a session does not transfer this
authorization.

## Separate sessions: the `sessions` tool, only when the user asked

Default to `task`. A separate top-level session is a different tool with a
different cost, and the `sessions` tool (`op=spawn`) opens one from inside a
session:

- Use it when the USER explicitly asked for separate parallel sessions to
  fully delegate work — independent workstreams that must outlive this turn, or
  a large fan-out of them. A `task` child takes one prompt and then ends, so it
  cannot be a long-lived workstream; that shape is what `spawn` is for.
- A spawned run is a listed workstream by default: the operator's sidebar,
  `/resume` and the phone list show it, labelled with the session that opened
  it. `visibility="ephemeral"` is the explicit opt-out, only for a throwaway
  run the operator did not ask to see.
- Never use it to get around a missing `task` tool. A session that does not
  hold `task` may not create subagents at all: do the work yourself, and report
  a genuine blocker with `hub` to the session that delegated to you. A session
  that DOES hold `task` is the only one the guard lets spawn — it reads the
  caller's live inventory, so this is enforced, not advice.
- Never use the interactive path from inside a session (`lop`, `lop --resume`,
  `--tui`). An agent has no terminal, so that opens a front end on the
  operator's screen rather than work of yours.

A run opened without `--workstream` — or spawned with
`visibility="ephemeral"` — is stamped `origin.json` = `agent-shell`: it will
not appear in the operator's `/resume` picker, desktop sidebar or phone list as
a chat they started. It is not hidden — `lop sessions` lists the live run,
`exec` prints its id, and YOUR route back to it is the `sessions` tool:
`op='peek'` while it runs, `op='resume'` once it has stopped (where the tool is
absent, the CLI fallback is `lop exec --resume <id>`).
The bare `lop --resume <id>` form belongs to the operator: it is the
interactive path, which stays refused for every agent shell (see above). A
`spawn` (or an explicit `--workstream` on the CLI) stamps `agent-workstream`
instead: the operator's lists show it, labelled with the session that opened
it — and where the tool is absent, the CLI fallback is `lop exec --workstream
--name <name> "<task>"`.

## Roles: `task(agent=...)`

`agent` names the ROLE a subagent runs as. A role supplies standing guidance and may restrict the child's tools, so the delegating prompt carries the TASK and the role carries how that kind of work is done well.

```
task(display_name="Review PR #135", prompt="Review PR #135 ...", agent="reviewer")
```

Roles resolve from the operator's registry first, then from packaged starters (`reviewer`, `coder`, `architect`, `manager`, `designer`, `scout`, `ux-reviewer`, `tui-designer`, `copy-reviewer`). `designer` is the consolidated Design + UX role (covering both visual craft and live interaction flows in one pass); `ux-reviewer`, `tui-designer`, and `copy-reviewer` remain focused specialist starters when a narrow pass is needed. An unknown name is not an error: it launches an ordinary full child.

A role's tool allowlist is a capability boundary, not advice. A `reviewer` has no `edit`/`write` — it reads and runs tests but cannot alter what it reviews, which is what stops a reviewer from silently reviewing its own patch. Roles that do not coordinate also lose `task` (and every child loses `wake`); a child that can still start a background `bash` keeps `jobs` and `wait` for its own jobs, so it can block on one without going deaf to hub messages.

The boundary is drawn around CHANGE, not around reach. An allowlisted role keeps full read-only reach: `web_search` and `web_fetch` (retrieval with no local side effect), and the MCP tools its parent had already enabled. It cannot enable NEW MCP tools — `read mcp://<server>/<tool>` renders the reason instead of a schema — so a restricted child can never widen its surface past the parent that delegated to it, while `read mcp://` discovery still answers. The denial is inherited by everything below it: a restricted role that delegates (a `manager`) cannot get a plain child to enable a tool on its behalf, because the child of a restricted agent is restricted too, at any depth. It also survives `hub op='resume'`, including a resume after the process has restarted: the denial is persisted on the child's roster record rather than re-derived from its role, because a rebuild against the root session cannot recover it. A `scout` is read-only in the sense that it changes nothing; it is not offline, and a research role that could not search the web would be structurally unable to do its job.

Because a role's allowlist is persisted into its registry row when it is installed, a role installed under an older release names an older tool set. The read-only network tools are re-admitted as a FLOOR at child construction (`_with_network_floor` in `harness/subagent.py`), so an old row regains them without the harness rewriting the operator's profile behind their back. Nothing else is floored: write and execution denials come only from the allowlist.

Before a subagent's terminal handoff, it must close any browser surface it owns
with `browser action=close`, following the inherited system lifecycle rule and
its narrow exceptions. Runner disposal already calls the child's `dispose` in
a `finally` path and closes a leftover surface, but that is crash/cancellation
fallback: when writing a custom task runner, put child disposal in `finally`,
and do not use teardown as routine per-turn cleanup.

Use the `agent` tool to work with roles and specialists:

- `search` — which role fits a task, by meaning. Use it when you are about to delegate something specialized and are not sure a role exists.
- `list` / `show` — what exists, and what a role actually says. When an installed role's instructions have diverged from the packaged starter of the same name, `show` prints the packaged text alongside yours, so you can read (and copy back) what an edit replaced.
- `install` — pull a packaged starter into the registry on first need. It is idempotent: an already-installed role is left exactly as it is, so a concurrent second launch cannot clobber your edits. It is therefore NOT a restore.
- `reset` — the restore verb. Puts the packaged starter back over a role that was INSTALLED from that starter and then edited, and prints every field it replaced (instructions, `description`, `tools`, `effort`, `delegate`) so the overwrite is recoverable by copy-paste. It restores on evidence, not on name: a role is overwritten only when it carries an install record, or when its prose still matches the packaged text byte-for-byte and so holds nobody's writing. A role you authored yourself is refused rather than overwritten, including under a starter's name such as `scout`.
- A role with no install record (one installed before that record existed, or one you wrote under a starter's name — the two are indistinguishable, so the tool does not guess) is never overwritten. It is not a dead end: `show` still prints which fields differ and the packaged values, and `op='update'` applies them. The tool has no delete or rename; removing an agent outright is `local-operator agents delete --name <name>` at the shell, which also deletes its conversation history.
- `create` / `update` — author a role (`kind='role'`, the default) or a specialist (`kind='specialist'`), or FIX one whose guidance produced a bad run. Write `description` as the trigger condition ("reviewing a merge request"), not as a job title, because that text is what `search` matches. `instructions` are the reusable BASE behaviour; a team layers collaboration and project briefs on top without rewriting them. Optionally set `label` — the human spelling a listing paints (`UX Reviewer`) while the name stays the addressing key. A label is display-only: it never addresses a role, never joins a name-collision check, and never rides the hub publish wire. An empty label derives from the name; supplied labels are free text (spaces allowed), capped at 80 characters.
- `sync` — pull the latest for installed starters and hub-pulled agents. An installed starter updates in place when the packaged prompt moved and your copy is unedited; an edited starter is refused rather than overwritten, and taking the packaged text back is `op='reset'`. A hub-pulled agent merges three-way; `resolve='local'|'remote'` decides a conflict and can never discard the user's copy. The hub arm needs a Radient login and degrades per row without one — the starter updates still run.

When a user asks for a named specialist — "create a User Dashboard Agent that knows our release practices" — that is `kind='specialist'` with a real instruction set, not a one-off prompt. Put it on a team roster later rather than baking the team into the agent.

### One profile, three surfaces

A registered role or specialist is modular: the SAME profile is (a) launchable as a subagent via `task(agent=...)`, (b) directly usable in the current session via `/agent <name> <message>` (bare `/agent` lists roles and specialists; `/agent <name>` alone adopts the profile's instructions for this session) — in a session with no team attached, since a team owns the session's agent slot — and (c) placeable on any team roster. Author once, and it must work on all three surfaces — so satisfy the strictest surface's naming rule: no spaces in the name (it becomes a slash-command argument parsed at the first whitespace, the same constraint the teams guide states for team names). Ordinary conversational agents are not exposed on any of these surfaces.

**A team closes this slot.** `/agent` adopts the profile into the session's agent slot, and a session that has a team attached does not have one to give: the team's manager is the speaker (`guide://teams`). So while a team is attached, `/agent <name>` and `/agent clear` are refused with the reason and the remedy (`/team clear`), attaching a team replaces whatever profile was adopted before it, and the effective identity is exposed to clients as `effective_identity: {speaker, team, role_of_speaker}` in the session's frontend state. Detachment is `/agent clear` when no team is attached, and `/team clear` when one is.

**Name versus label.** The name is the KEY — the no-spaces slug every surface addresses by (`/agent <name>`, `task(agent=...)`, `--agent`, `--profile`, team rosters). A LABEL is the optional display spelling a listing paints instead of the slug (`ux-designer` reads as `UX Designer`); it is display-only, so you never address a role by its label, and it never affects collision or resolution rules. With no label the raw name is shown, and a label that only restates the name (case aside) is suppressed as noise. The packaged starters ship their canonical labels (`UX Reviewer`, `TUI Designer`), so an unretitled role already reads well.

When a delegated run goes wrong in a way the role should have prevented, update the role rather than only patching this one prompt. That is the mechanism by which review guidance improves instead of being re-derived every time.

## Agent Hub: pull, push, update

- `local-operator agents pull --id <id>` copies a hub agent (add `--org <tenant>` for an organization's). The pull remembers the hub id and the text it pulled — the *baseline*.
- Updates are a three-way merge of baseline, your copy and the hub's. What each side changed is kept; a section you deleted stays deleted, one the hub deleted goes; a shortened paragraph stays shortened. Both sides editing the same sentence is combined by your default model when the meaning is preserved, otherwise left for you.
- **Built-in starters keep themselves current when your copy is unedited.** The packaged prompt is version-stamped, and a launch classifies every installed starter and auto-applies the updates it can prove landed on an unedited copy — the same classification `local-operator agents sync` uses. `agents.auto_update.seeds` (default on) turns the launch pass into report-only; either way, an untouched starter's drift is reported as a notice (applied, or update-available, or held when it would change the role's tools/effort/delegation), and an edited starter whose packaged text moved is reported too when the install record can prove both versions. An edited starter is never touched without an explicit replace: `local-operator agents sync --name X --replace --yes` takes the packaged text (echoing what it discarded), and `op='reset'` restores it too. A matching name alone never proves seed origin. Stale registered engineering roles get a runtime `guide://delivery` pointer on `/agent`, team manager attach and child launch, not in stored text or `op='show'`. A bound team normally keeps its attached briefs and role snapshot for manager and children; live tier/effort overrides are separate. Runtime guidance does not refresh that snapshot: a verified team-follow update or reattach is a separate path.
- **Hub-pulled items** auto-update by default (`hub.auto_update.agents`); off, an available update still shows in `local-operator hub status` (the same payload the desktop sidebar polls) and you apply it yourself: `local-operator agents sync --name X`. `--prefer local|remote` decides a conflict. `--replace --yes` (CLI/UI only) discards your copy for the hub's and echoes what it discarded. `--check` reports without applying (it still refreshes the hub status store) — and it covers the starter arm too: a behind starter answers `update available` instead of *not installed*, and neither `--check` nor `--dry-run` writes an agent row (the hub arm's status store and the pre-existing class backfill are the documented exceptions).
- Organization items: `op='org_pull'` pulls new ones AND applies available updates to linked ones (conflicts reported, never forced), asking the user itself when no standing consent covers it. Never hand a user `lop` commands for this.
- The `agent` tool's `op='sync'` runs both arms mid-session; `resolve='local'|'remote'` decides a conflict. It can never discard the user's copy.
- **Per-link policy.** Each linked item carries two independent policies: `subscribe` (unattended inbound updates; default on) and `auto_push` (unattended outbound publication; default **off**). `local-operator hub links` lists every link — healthy or not — with its source, scope and policy; `local-operator hub link set <link-id> --subscribe false` or `--auto-push true` edits one, under a policy-revision check so a concurrent edit is refused, not clobbered. Enabling `auto-push` needs the deployed server to attest its atomic revision-CAS — and, for a skill link, the skill family (`sync_contract.skills >= 1`) on that link's source — plus an agreed point between local and hub (a pull that integrated the remote, an adopt of an equal copy, or an accepted manual publish seeds it; without one the link reports the named `no-receipt`) and a deliberate `--confirm-public-egress` for a public origin; until then it is reported as not eligible, never faked. A manual pull/check always works regardless of either policy. One local agent has ONE writable origin: linking it to a second source is a separate local copy, not an in-place relink.
- FAQ — *Will a pull/update overwrite my local changes?* No: edits and deliberate deletions on your side survive. A hub merge backs up what it replaced under `hub/backups/` and echoes it; a starter update echoes the packaged text it replaced (no backup). *Will my publish clobber someone else's edits?* Nothing merges on the way out — the three-way merge above is the pull side only, and its push-side half is not shipped. A publish creates a listing unless you name an existing one: `lop teams push --id <hub-team-id>` and `lop agents push --hub-id <listing-id>` republish (overwrite) that listing, showing what would be removed or added and asking you to confirm first; an organization still refuses a name it already holds (`name_taken`).
- Publishing through the hub previews first: `local-operator agents push --name <agent> --org <tenant>` and `agents push --name <agent> --hub-id <listing-id>` run the reference check, show every value that would be generalized (values → placeholders, with occurrence counts), and ask you to confirm the pinned result before anything is sent (`--preview-only` stops after the diff and exits 2; a scripted push needs `--yes`; declining exits 3). `teams push` behaves the same.
- FAQ — *Can I list or bulk-pull my organization's whole catalogue?* Organization catalogues are a Radient Team feature.
- Best practice: pull once, edit freely, let updates flow. To drop a section for good, delete it — do not blank it. Publish after an update, not before.

## Teams

A team is a named roster of these agents under one manager, plus collaboration and project briefs that do not belong on any one agent. Read `guide://teams` before creating or modifying a team, and before answering a question about how teams work.

## Awaiting delegated work

`wait` returns the moment a job settles, a message arrives for you (a peer session's `send`, a scheduled wake, a subagent's `hub` note), or you are steered — so a long budget strands nothing, and the right budget is the one that covers the whole job. Estimate how long the thing you are awaiting should take and set one `wait_ms` (up to 3600000 = 60 minutes) for all of it: a CI pipeline its whole expected run, a review or remediation round 20–45 minutes, a build its known duration.

Why this matters: a short budget does not make the result arrive sooner; it costs a model round trip to learn the work is still running, and every such poll re-sends the whole context. Past the provider's 5-minute prompt-cache TTL it also rewrites the cache from scratch — measured on real transcripts, five-minute polling on 10–90-minute jobs turned one wait into chains of up to twelve, each a full-context call. A wait that expires is the cue to look at the job (`jobs`, `hub op='peek'`) and re-estimate, not to re-issue the same short poll. Use short waits only when you must manage progress along the way (a training loop, a staged rollout) — then `jobs op='peek'` between waits, so each short wait feeds an incremental read rather than a blind retry. Pass a LIST of job ids to wake on the first of several to finish, which is how to await a fan-out without polling each child in turn.

Use `jobs` to inspect background work, and `hub` to question or steer a running child rather than cancelling and relaunching it. Independent slices go out as ONE `task` call (`tasks` plus a shared `context` that states the goal and constraints once), and the role supplies how the work is done well — `agent="reviewer"` rather than hand-written review instructions. To see what a quiet child is doing, `hub op='peek'` reads its transcript (ranged, so it stays cheap) without spending its attention; a question sent with `hub` waits until a busy child finishes its current step, so give it minutes, or peek instead of re-asking. `hub` also cancels, pauses and resumes children (a whole batch at once) against their own transcripts; pausing a manager pauses its running subagents too, and resuming it resumes them under it. `hub op='set_model'` moves a running child to another model (or back to its recovered primary) without pausing it. Inside a subagent, `hub` is how you reach the agent that delegated to you: answer its questions, and speak up unprompted when you are blocked or the task turns out to be wrong. A peeked window with image results ends with an `images in this window:` line naming the child's image file paths, plus a `read` hint line — the image lives in the child's session, so `read` that path in your own session to display it in this session's tool trace — broadcasting it in your tool group for the user to follow along and letting you verify the visual yourself before reporting — or embed `![caption](/abs/path.png)` (absolute path) in your chat reply to also render it inline on desktop. A child that verifies a visual should report the image paths in its report so its parent can show them the same way.

## Reuse, ephemeral, durable: the scope ladder

A role you author from a session is CONVERSATION-SCOPED by default. That is the right home for a hat this task needs and the next conversation does not:

1. **Reuse** — list/search the registry. An account role (or a packaged starter) that fits is always the first answer: it is usable in every conversation.
2. **Ephemeral** — `agent(op='create')` with no `scope`: where the host has a conversation store, the role lives for this conversation only. It is usable for the rest of it (`task(agent=…)`, `/agent`, a team roster), survives restart and resume, is invisible in every other conversation, and is removed with this one. A fork starts with a COPY of this conversation's roles, after which the two sets are independent: editing or deleting one never touches the other. `agent(op='delete')` cleans one up early; it cannot delete an account role.
3. **Durable** — a role saved in the user's ACCOUNT and visible everywhere (`scope='global'`). Choose it when the role should outlive this conversation, never by silent promotion; a clean local agent saves it itself (below). On a host with no conversation store, omitting `scope` writes the account. `install`/`sync` keep their approval card; `sync` is account-only (its refusal names `lop agents sync`).
4. **Promote** — when the user later asks for an existing conversation role to be available elsewhere, `agent(op='promote')` copies it into their account. It needs their own confirmation, and the account copy is independent from then on: this conversation keeps its own row. Without a grant the refusal names only the TUI `/agent promote <name>` verb, which the user must run themselves — there is no retry through the tool. An account name collision is refused; `confirm_replace` is only for when the user asked to overwrite it.

A clean local agent (top-level, or a subagent whose whole lineage read no untrusted input) creates, updates and reverts account agents/teams ITSELF: no owner wording, no card; the receipt shows the changed fields, diff and a separate revert call (`op='revert'`, `backup_id=…`). A hub-linked row is no exception: the write edits your local copy, and publishing is a separate step. A run that read a peer, Team Bridge or remote prompt files a proposal instead: the user reviews and clicks Approve all / Deny all in Agents → Waiting for your approval (syncs the conversation automatically — no chat confirmation needed), or you open ONE batched review card with `profile_proposal op=apply ids=[...]` (`id` for one). Never use the `ask` tool to ask proposal permission: ask answers never apply profiles. A trusted pending proposal may be applied with `profile_proposal op=apply`. Packaged reset/install/sync/promote keep their explicit approval card. Edit long instructions losslessly: `op='show'` prints a short field whole and a long one as a pointer; read the long one page by page with `field=<name> part=1..K` (each page states the revision, the field's sha256 and its exact span, and the pages concatenate exactly). Patch with `edits=[{field, old, new}]` (omit `old` to append) — they apply to the stored text, so nothing you did not name is lost. A whole rewrite that drops lines needs `replace=true` — your own acknowledgement that the removal is intended, distinct from `confirm_replace`, the person's confirmation for other operations — plus that `base_revision`.

That gate is discipline, not a boundary: it stops an agent from silently rewriting the account-wide definitions every later conversation inherits, and it does not stop a same-uid shell (sandboxing is a tracked follow-up). No auto mode answers it: `/approvals auto` and `--yolo` leave the card standing, as they do a community post. A typed `apply pp_…` is the card-free route, but only from a local attach (such as a local pane or CLI prompt) — a remote prompt (relayed phone, mesh drive, peer send) is stamped as not the owner's typing, so it waits for the card, which requires a capability proof or verified operator/device signature (an unpaired phone cannot answer).

Account rows are never migrated, rewritten or deleted by this mechanism. A conversation role can shadow nothing: a create whose name already exists in the account is refused with reuse guidance, because a session row would otherwise change what `task(agent=<name>)` launches here.

## Selection rule

- Existing specialist with relevant durable instructions or state: list the registry, inspect the descriptions, then run that registered agent.
- Independent slice of the current task: spawn a task subagent, with a role when one fits.
- Work that shares mutable decisions or must happen in order: keep it in the current agent rather than paying coordination overhead.
- No clear specialization or concurrency benefit: do not delegate.

Never inject or enumerate every registered agent speculatively. The registry can be large and may contain private descriptions; discover it only in response to a relevant task.
