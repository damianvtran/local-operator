---
name: configuration
description: Set Local Operator custom instructions, system prompt, standing rules and AGENTS.md-style defaults; configure providers, models, credentials, and config file locations.
---

# Local Operator configuration

## Desktop background visibility

Use `setting(op="propose", key="desktop.background", value={"mode":"visibility","target":"both","opacity":0})` to propose hiding the background on both chat screens without removing it. This is device-local, not a `config.yml` edit. The user must apply the preview. See `tool://setting` and `guide://image-generation` for targets, relative adjustments, theme resets and new images.

## Find the effective files first

The backend configuration root is:

1. `$LOCAL_OPERATOR_CONFIG_DIR` when set; otherwise
2. `~/.local-operator`

This rule is the same for a pip install, an editable source install, and the backend started by the downloaded desktop UI. The desktop app's private Python virtual environment changes where the package is installed, not the backend configuration root. The UI also has Electron-owned window/session settings under the operating system's application-data directory; those are not `config.yml` and do not control the backend model.

Use the CLI to avoid guessing:

```bash
local-operator config create
local-operator config open
local-operator config list
local-operator config instructions
```

`config create` and `config open` print the resolved backend path. Main files under that root include:

- `config.yml`: provider, model, compaction, retries, variables, TUI, and retention settings
- `system_prompt.md`: the user's custom instructions, added to every session's system prompt
- `secrets/store.db`: the encrypted secret store — credentials from `lop secret`,
  the provider keys a login or `lop credential update` writes (`LOP_PROVIDER_*`
  rows), and anything migrated out of the retired plaintext `credentials.env`
  (which was deleted in PR2; `lop secret migrate-env` is the last thing to read it)
- `mcp.json`: user-scoped MCP servers
- `agents/<id>/agent.yml`: persistent agent profiles
- `sessions/`: ephemeral transcripts

## Reading this build's source

`lop` runs from an installed GENERATION, not from a checkout: the repo tree is
the dev copy and lags whatever you just ran. Resolve the build first, then read
its files:

```sh
lop --version                       # e.g. v0.106.7, the build to read
readlink ~/.local/share/lop/current # -> .../generations/<stamp>-<version>
```

The package root sits under that generation:

```
~/.local/share/lop/generations/<stamp>-<version>/tools/local-operator/lib/python<major.minor>/site-packages/local_operator/
```

`<stamp>` is the build time (`20261117T160453Z` shaped) and the interpreter
directory follows the build's own Python (3.12 on this host). Read the pointer
with `readlink` rather than guessing a directory name — a machine with several
installs has several generations, and only one of them is the code answering
`lop --version`.

## Custom instructions (the system prompt)

Standing user preferences — commit conventions, review gates, where projects live, how to address the user — go in one file:

```
<config root>/system_prompt.md
```

That single file is what the desktop UI's Settings → **Instructions** box edits and what `GET`/`PATCH /v1/config/system-prompt` reads and writes, so the CLI, TUI, server, and desktop app all share one definition of "custom instructions". There is no `custom_instructions` key in `config.yml`; writing one does nothing. A user-scope `AGENTS.md` **is** read, but from the shared agent-tool directory and read-only — see "Imported instructions" below.

To install or update them, write the file directly, resolving the root by the rule at the top of this guide so the commands stay correct under `LOCAL_OPERATOR_CONFIG_DIR`:

```bash
CONFIG_ROOT="${LOCAL_OPERATOR_CONFIG_DIR:-$HOME/.local-operator}"
mkdir -p "$CONFIG_ROOT"
$EDITOR "$CONFIG_ROOT/system_prompt.md"
```

Copying instructions in from another agent harness is a plain file copy — the format is just markdown, most commonly a bulleted list of standing rules:

```bash
CONFIG_ROOT="${LOCAL_OPERATOR_CONFIG_DIR:-$HOME/.local-operator}"
mkdir -p "$CONFIG_ROOT"
cp ~/.some-other-agent/AGENTS.md "$CONFIG_ROOT/system_prompt.md"
```

How the content is used:

- It is appended to the packaged persona inside the **first** system block, wrapped in a `<user_instructions>` tag, under a "User's custom instructions" heading. Framing is "the operator's default expectations"; an explicit instruction in the live conversation still wins.
- It is read **once, at session start**, and closed over for the whole session. That block is byte-stable for prompt caching, so re-reading it per turn would invalidate the cached prefix. **In the CLI and TUI an edit takes effect in the next session, not the running one** — restart to pick it up. The server and desktop app build a session per turn, so there an edit lands on the following message.
- Subagents inherit it, for the same reason they inherit `/goal`: a machine-wide preference must not depend on the parent remembering to restate it in a task prompt. A child re-reads the file when it starts, so a subagent launched after an edit can see newer instructions than its parent.
- An agent profile's own `agents/<id>/system_prompt.md` is **appended to** the global file, not a replacement — a profile specializes behaviour without discarding machine-wide preferences. Set it with `agent_registry.set_agent_system_prompt` or the agent system-prompt endpoint.
- An unreadable file degrades to "no custom instructions" rather than failing the session, and undecodable bytes are replaced rather than discarding the file, so a bad edit never costs a startup or the rest of your preferences.

The content is capped at 64,000 characters, past which it is truncated with an explicit marker and a logged warning, because it is re-sent as the cached prefix of every request. The global file and an agent profile's prompt are bounded separately so neither can crowd the other out: each is guaranteed at least 16,000 characters and may spend whatever the other leaves, so a file under that share costs the other source nothing.

Keep the file free of secrets and of absolute home paths (prefer `~/`) when it may be shared. For task-specific knowledge that should load only when relevant, prefer a skill (`extensions` guide) over adding bulk here: this file is in context for every single turn.

### Imported instructions (`~/.agents/AGENTS.md`)

Local Operator also reads `~/.agents/AGENTS.md`, so one set of standing preferences can serve several harnesses without a second copy under a lop-specific name. There is no standard for *user-scope* agent instructions — the agents.md spec covers repository files only — but the **filename** has converged, and `~/.agents/` is a tool-neutral directory with more than one independent implementation (Cline, Factory droid). Local Operator chose it because it already scans `~/.agents/skills`, so this needs no new relationship with a path it does not already know. `~/.local-operator/AGENTS.md` is deliberately **not** read, since with both it and `system_prompt.md` present there would be no single answer to what `GET /v1/config/system-prompt` returns or where `PATCH` writes.

Other harnesses keep their user-scope instructions elsewhere — Claude Code in `~/.claude/CLAUDE.md`, Codex in `~/.codex/AGENTS.md` — and Local Operator does **not** read those paths. Point it at one with the redirect below if that is where your rules already live.

- **Read-only.** `system_prompt.md` remains the sole write target of Settings → **Instructions** and `GET`/`PATCH /v1/config/system-prompt`. Local Operator never writes an imported file.
- **Order and precedence**: imported file first, then `system_prompt.md`, then the selected agent profile's prompt. Later text reads as the more specific instruction, so your own `system_prompt.md` wins over the shared file and the profile outranks both.
- **Redirect or disable** with `LOCAL_OPERATOR_ECOSYSTEM_INSTRUCTIONS`: a colon-separated path list (`;` on Windows) that *replaces* the default set, and an **empty value disables the import entirely**.

```bash
export LOCAL_OPERATOR_ECOSYSTEM_INSTRUCTIONS=~/.config/AGENTS.md:~/team/AGENTS.md
export LOCAL_OPERATOR_ECOSYSTEM_INSTRUCTIONS=   # off
```

Each imported file is capped at 64 KiB at read; the assembled result is then bounded on the same 64,000-character budget described above. The imported text and the agent profile each hold a **16,000-character floor**; `system_prompt.md` has none and takes whatever remains. So a large imported file — written by another tool, and one you may not know is there — **can** truncate your own `system_prompt.md`, silently dropping its last rules: with a 40,000-character `~/.agents/AGENTS.md`, a 62,000-character `system_prompt.md` is cut to 47,998. `local-operator config instructions` marks the file that lost text with `Truncated:`, and truncation is logged as a warning.

**Watch the duplicate collapse.** Content byte-identical to `system_prompt.md` (whitespace-stripped) is loaded once instead of twice. The collapse is keyed on a digest of the **whole file**, so a `system_prompt.md` that is a *superset* of the shared file — shared rules plus a lop-only overlay, the natural arrangement when maintaining one rule set across harnesses — does **not** collapse, and you pay for both copies in the cached prefix of every request, in every session and every subagent. Check with:

```bash
local-operator config instructions
```

It prints each source, its resolved path, characters read versus included, and whether it was collapsed or truncated — never the contents. A duplicated span is named explicitly, so you do not have to infer it from the counts:

```
│ 2. system_prompt.md
│    Path: ~/.local-operator/system_prompt.md
│    Read: 1,124 chars   Included: 1,124 chars
│    Overlaps: contains source 1 verbatim (1,079 chars); both copies are sent
```

The row names the other source by its **row number** in the same box, since several imported paths all print as `imported`. It reads either way round — the migration case, where the rules moved into `~/.agents/AGENTS.md` and grew there while the old `system_prompt.md` was left behind as a subset, prints on the smaller file instead:

```
│ 2. system_prompt.md
│    Overlaps: verbatim inside source 1 (1,079 chars); both copies are sent
```

An `Overlaps:` row means you are paying twice for those characters on every request. Fix it by keeping the shared file and the lop-only file **disjoint** — move the overlapping rules out of whichever file is the copy — or, when one is wholly inside the other, by deleting the subset or making the two byte-identical, which collapses instead.

Two rows with no `Overlaps:` line are not a certificate of no duplication: the check is whole-source containment with a 200-character floor, so it does not catch two files that share a paragraph while each holding rules the other does not, and it does not report spans under 200 characters. It also stays silent for a source the size cap already cut — that row carries `Truncated:` instead, and a claim that both copies are sent whole would be untrue of text the prompt partly dropped.

## Set the default provider and model

```bash
local-operator config edit hosting openrouter
local-operator config edit model_name openai/gpt-4.1
```

Use a provider/model pair that the selected provider actually serves. One-session overrides do not rewrite the file:

```bash
local-operator --hosting anthropic --model claude-sonnet-4
local-operator --hosting openrouter --model openai/gpt-4.1 exec "summarize this repository"
```

For a **new conversation**, resolution precedence is agent profile, then CLI flags, then `config.yml`. The concrete provider/model pair is sampled at startup or `/new`; editing shared defaults never switches existing conversations. `/model <provider>/<id>` switches only the current conversation, and `/model saved` explicitly adopts the latest default there. `/model default` still saves the launch default and switches its owning conversation, not siblings. To switch ANOTHER running conversation, use `lop model <target> <provider>/<id>` (or the `send` tool's `model` parameter from an agent): the target validates the pair against its own config and credentials and applies it like its own `/model` (see guide://peer-messaging). Children already running keep their model; new and resumed ones follow the switch.

Resume and fork retain the conversation's saved selection, even after defaults or the previously bound agent profile change. A deliberate `--hosting`/`--model` on resume overrides that selection: `--model` alone retains the saved provider; `--hosting` alone uses that provider's default model. Subagents inherit their launching conversation's selection unless a role/tier pin overrides it. Per-run `task(model="inherit")` bypasses role pins; `task(model="provider/id")` pins an exact model when `subagents.model_choice=model`. Batch items and `hub op=resume` support the same override. Omission preserves defaults or the saved run selector on resume; explicit inheritance follows the real parent across switches and restarts. Neither form rewrites config or profiles. Provider failover remains a separate effective route, not a replacement global default.

Older transcripts recover the latest usable primary-model observation from their selection journal or frontend checkpoint. If none exists, the runtime samples the current default once and announces that recovery; it cannot reconstruct an unrecorded historical model. Selections become durable when the runtime admits real work, so merely opening and abandoning an empty draft does not create a conversation on disk.

Manage secrets separately; never place API keys in `config.yml`:

```bash
local-operator login openai
local-operator login anthropic
local-operator credential update OPENROUTER_API_KEY
local-operator login-status
```

This block is where a credential gets *configured*; one the **user** captures
from a browser is documented in its own guide — read `guide://qwencloud` for the
QwenCloud console ticket behind `/usage` rather than restating its capture
ritual here.

## Configure quota-aware account and model fallback

Fallback order lives under `values.retry.fallbackChains`, and the routing engine
around it — multi-account rotation, the quota reserve, cooldowns back to the
primary — is documented in one place: read `guide://failover`. Two guides
asserting cooldown semantics is how they drift apart.

In the TUI, `/failovers` prints the live cascade and which provider is serving.


## Configuration sections

`values` in `config.yml` accepts these current groups:

- `aida.cadence`: `interval_hours` (`0`, whole number 0–168) selects intrinsic check-in timing. Zero/unset keeps daily local `at` (`08:30`); positive values use elapsed hours (set `4` for every four hours), ignoring `at`. The interval anchor survives restarts; missed ticks catch up once, then return to the elapsed grid. A mode switch preserves an already-owed check-in. `paused` still suppresses cadence, and resume skips hold-suppressed ticks to the next future grid point. All keys are in the shared live `/settings` registry; see the Aida README for persistence/ownership semantics.
- `hosting`, `model_name`: global model defaults
- `auto_save_conversation`: legacy conversation persistence switch
- `compaction`: `enabled`, `strategy`, `reserve_tokens`, `keep_recent_tokens`, `threshold_percent`, `threshold_tokens`, `auto_continue`, `mid_turn_enabled`. A pass fires when the context passes `min(threshold_percent * context_window, threshold_tokens)` — the smaller of the two, defaults `0.80` (80% of the window; `80` is accepted and means the same) and `400000` tokens. On a 1M-token model that resolves to 400k; on a 200k model to 160k. Lower either knob to compact earlier; the legacy `max_threshold_tokens` key is read as `threshold_tokens` with a rename warning.
  - Compaction advisor (**BETA, off by default**): `advisor_enabled` (`false`), `advisor_every_n_turns` (`20`), `advisor_floor_tokens` (`200000`), `advisor_trigger_tokens` (`300000`), `advisor_min_confidence` (`0.6`), `advisor_timeout_s` (`30.0`), `advisor_max_calls` (`200`), `advisor_cooldown_turns` (`60`). The size trigger above cuts on recency, which can land in the middle of a task the agent is still working on. With `advisor_enabled: true` the model is asked, off the turn's critical path, whether the context is at a natural task boundary worth compacting early — advice can only make a pass fire **earlier**, never later, and never below `advisor_floor_tokens`. The pass it triggers also runs in the background and applies at the next safe boundary, so an early pass does not stall the conversation; a pass at the ordinary ceiling and a manual `/compact` stay synchronous. The advisor is not consulted below `advisor_trigger_tokens` (no problem to solve yet), is asked at most every `advisor_every_n_turns` turns, is suppressed for `advisor_cooldown_turns` after a pass it caused, and switches itself off for the session if its passes stop reclaiming meaningful headroom. Note `advisor_max_calls: 0` means **no calls at all** (the advisor is off), not "unlimited" — it is a spend ceiling, so zero fails closed. Each call re-reads the conversation, which is affordable only because it rides the provider's prompt cache; leave the default threshold at `400000` rather than lowering it to imitate this, since the point is to keep the full ceiling available while compacting earlier when there is a good place to cut. Field-level descriptions live on `CompactionSettings` in `local_operator/compaction/thresholds.py`.
  - Prompt-cache keep-alive: `keepalive_mode` (`chief_of_staff`; also `always_on` or `off`), `keepalive_max_consecutive` (`4`), `keepalive_daily_max` (`24`). An always-on session idle-exits and is relaunched per message, so a quiet hour lets its 1-hour Anthropic prompt cache expire and the next message re-writes the whole context at cache-write price (measured on a ~200k chief-of-staff session: a median $1.98 per cold start, against $0.08 for a warm re-read). While the mode covers a session, every turn end arms a hidden wake for 55 minutes after the request that last used the cache; when it fires, the session sends one read-only request over the same prefix (nothing joins the conversation; it shows up only as `cache_keepalive` in usage analytics) and re-arms, at most `keepalive_max_consecutive` times per idle gap and `keepalive_daily_max` times per session per 24 hours. `chief_of_staff` covers only the chief-of-staff session, `always_on` also covers the session named in `team_bridge.session`; subagents never ping. It runs only on the 1-hour cache, never on a fallback route, and stops a chain whose request read less than half the context, whose prefix changed (new tools, a new system epoch, or history the last request sent was rewritten or removed, as compaction does), or whose provider call failed. Messages added after that request without a turn (a quiet peer message) do not stop it: the ping sends them as a small uncached tail and still reads the cached prefix. A matching prefix digest only proves the journalled replay did not change, not that the ping re-sends the bytes the last request cached — where an earlier turn of the same runtime journalled a continuation's state delta ahead of the reply it follows in memory, that swap sits inside the cached span from the next turn on, so the first ping after a relaunch pays one cache write for the span after the swap and the chain then ends on the low-read stop (bounded at one write per chain). Every arm decision is logged at INFO (`cache keep-alive arm (attempt N): <reason>`), a successful arm (`armed`) as well as a refusal. It never runs while Radient Saver reduces (or may reduce) the session's turns, since the ping is not reduced and would re-write a prefix the next turn does not send. That Saver check is local (no network read) and deliberately over-reports: a signed-out or no-credit account with Saver selected still reads as reducing, so such a session quietly keeps nothing warm and pays one cold write per idle gap instead (logged only at DEBUG). Pings continue while the chief of staff is paused: they produce no message and are bounded by the caps. The conversation stays byte-identical; the only transcript write is the hidden row's own `wake_schedules` entry (the fired row retired, the next one armed). `0` for either cap sends none.
- `retry`: `enabled`, `maxRetries`, `baseDelayMs`, `modelFallback`, `usageAwareFallback`, `usageReservePercent`, `accountSelectionPolicy` (`reset-soonest` default, `headroom`, `fair`), legacy `usageAwareAccountPick` (explicit strict `true` → `headroom`, `false` → `fair`, only when canonical policy is absent), and `fallbackChains` (snake_case spellings are also accepted). All policies honor eligible, compatible, unexpired success-derived local account leases before ranking. Policy saves hot-apply to the next unanchored request or expired lease, without invalidating a live anchor or resetting provider/model/effort fallback pins. Fresh configs emit only the canonical enum; resetting its settings row clears legacy overrides. See the failover guide for cached-report freshness, reset tolerance and bounded cache-lifetime heuristics — no guaranteed cache hit or extra ranking probes.
- `effort`: `auto` (default false) enables the zero-token local prompt-complexity classifier; `allowMax` lets high-complexity prompts select a model's maximum effort (default stops one rung below max)
- `variables`: non-secret named values exposed through the variable tools; environment values remain lower precedence
- `tui`: terminal UI settings such as `theme`
- `hub`: Agent Hub updates. `hub.auto_update.agents` / `hub.auto_update.teams` (default `true`: merge hub updates into pulled items; `false` still checks and shows "update available"), `hub.check_interval_min` (default `15`, 5-1440). Conflict merges use your current default model, resolved fresh for each merge. The legacy `hub.merge_model` config value is read for compatibility but ignored; it is not an editable setting. Live: read on every check. A desktop session start also asks for one check, throttled to one per two minutes and never awaited by the create. See the agents guide.
- `display.*`: TUI display flags. Each is a literal top-level key with a dot in
  it (`display.shimmer`, not a nested `display:` block). The composer family
  hides pieces of the input area, one boolean per piece, all default `true`
  (the shipped shape): `display.composer.band` (the status row under the
  input, which also carries the standing alerts: the disarmed-gate `!`, a
  parked connector, and MCP failures), `display.composer.chevron` (the prompt
  mark), and the per-segment keys `display.composer.model`, `.cwd`,
  `.context`, `.rate` (the last completed call's tok/s), `.cost`, `.duration`.
  A hidden segment is absent from the painted row — its cells go to the
  remaining segments — not blank. Set one like any scalar: `lop config edit
  display.composer.cost false`. Composer edits apply live to a running TUI:
  the band and input row repaint on the next change the config watcher sees,
  whether the edit came from `/settings`, `lop config edit`, or a hand edit of
  the file. The other `display.*` flags are listed, with their own effects, on
  `/settings` under Appearance.
- `display.composer.command` (default empty) adds ONE segment of your own to
  the band: a shell command whose first non-blank stdout line is painted beside
  the session figures, for information the harness does not know (an account
  quota from another agent tool's plugin, a CI or deploy state, a ticket). It
  runs through `/bin/sh -c` in the TUI's working directory every
  `display.composer.command_interval` seconds (default `30`, range 5-3600), and
  at once whenever either key changes. Its stdin is a JSON object:
  `{"session_id", "cwd", "model": {"provider", "id", "display_name"},
  "context": {"tokens", "window"}, "cost", "version"}` — reading it is
  optional, so a script written for another agent CLI's status line usually
  works unchanged. The first run happens at launch, before the session binds,
  so its payload may carry an empty `session_id` and a placeholder model; later
  runs carry the real values. Empty output clears the segment. A failure
  (non-zero exit, or a run longer than 10 s) keeps the last good reading in
  dim ink, clears it after three failures in a row, and raises one warning
  notice naming the reason (`exit 127`, `timed out after 10s`) per failure
  episode. Escapes, control and bidi-format characters are stripped, and the
  line is capped at 40 cells; at most 4 KiB of output is kept, the rest
  discarded as it streams. On a narrow terminal the reading is shortened with
  `…` before it is dropped, after the title and cost and before the working
  directory and context. The agent's `setting` tool refuses to write the
  command, because it runs on a timer with no approval card. That gate covers
  the `setting` tool only: an approved shell command (`lop config edit`, or an
  edit of `config.yml`) can still set it, as it can any other config key. Set
  it yourself with `/settings` or
  `lop config edit display.composer.command '~/bin/status.sh'`.
- `session.cleanup`: automatic removal of session directories, in TWO classes. One predicate (`resume.is_user_session_origin`) answers the LISTING question and so decides which class governs a directory; what the delegated class may actually DELETE is a separate, narrower allow-list (`cleanup.deletable_origins()`), so a hidden origin is not deletable merely for being hidden. Every removal is logged at WARNING and appended to `sessions/.cleanup-log.jsonl`; preview or run by hand with `lop sessions cleanup --dry-run` / `lop sessions cleanup` (one section per class; `--force` overrides the PARENT switch only, listing first and asking for a typed confirmation unless `--yes`).
  - **Your conversations** (everything the sidebar lists: no origin marker, `fork`, `agent-workstream`): **off by default**, nothing removes them unless `session.cleanup.enabled: true`. Limits: `max_sessions` (keep the N most recently active `/resume` rows; `0` = unlimited), `max_inactive_days` (by last activity; `0` = never), `max_total_bytes`, `remove_empty`. The 10 most recent, live claims/leases, armed wakes/monitors, unread spooled mail and the current session are never removed. These keys no longer see delegated sessions at all.
  - **Delegated work** (every hidden origin: `subagent`, `agent-shell`, `agent-config`, and any origin a later build mints): the class's policy is **on by default**, but only `subagent` and `agent-shell` are ever removed — `cleanup.deletable_origins()` is an allow-list and the fallback is KEEP. `agent-config` runs are **kept on purpose** (the operator starts them from the Agents page), and an origin nobody has named there is kept too; so these keys govern many sessions they will never remove, and the preview counts those as `kept_by_origin` and, in a dry run, names them. `session.cleanup.delegated.enabled` (default `true`) and `session.cleanup.delegated.max_age_hours` (default `48`, range **2-720**, i.e. 2 hours to 30 days; out of range is refused with `max_age_hours must be between 2 and 720 (30 days); got N`, and a hand-edited bad value is clamped, never below 2). Age is hours since last activity. A never-active directory is clocked by the birth stamp in `created_at.json`; only a MISSING or unparseable marker falls back to its mtime, then the directory's. A present-but-implausible stamp (before 2020-01-01, more than a day in the future, zero, negative, `NaN`) means **no clock**, and no clock means kept — it does **not** fall back to mtime, which can be stale for the same corrupt writer. Kept regardless of age: anything running or leased, with an armed wake or monitor, unread mail or an open ask; a child whose PARENT is live or active within the window (parents reach children through their `subagent-roster.v1.json`, so a child outlives its newest parent by at most `max_age_hours`; an unreadable roster of such a parent skips the whole pass); a session listed by an open project (children of a project-linked parent are NOT additionally pinned); a session whose `scratchpad/` holds a git repo (depth <= 4) with uncommitted changes, commits on no remote, a stash, or that cannot be inspected within 5 s (logged as `keeping <id>: scratchpad repo ... has uncommitted/unpushed work`; a linked-worktree `.git` file counts, and pruning the owner's stale worktree registration is `git worktree prune` in that repo). **The harness has no PR/MR registry, so work referenced only from a pull request cannot be protected.** A resumed old parent that asks for a reaped child gets the existing "gone" outcome. The pad-content layer is gated by `session.cleanup.delegated.scratchpad.enabled` (default `true`; `--force` runs it once when off) and has a fourth arm for plain non-git directory copies, `session.cleanup.delegated.non_git_copies.enabled` — **off by default**, because its proof is per file: every byte must exist at the same path in a merged tree of a reference repository (`session.cleanup.delegated.non_git_copies.reference_repos`, a pathsep-separated string or a list; `--reference-repo PATH` adds one for a single run). Preview the class read-only with `lop sessions cleanup --dry-run --report-non-git-copies`: it lists every candidate, its bytes, what is provable and the keep reason, and removes nothing. `session.cleanup.delegated.non_git_copies.hold_sessions` is the operator's per-session reservation: a pathsep- or comma-separated list of session ids this arm refuses with reason `operator hold` even when the proof passes (a hold outranks proof). It is scoped to this arm; the general per-session value hold below outranks every pass.
  - **First run on a long-lived store** drains in batches of 100 removals (10 ms yield each, 30 s budget per pass) and continues on the next pass (5 s later), re-reading the policy between batches, so turning it off stops it at the next batch; afterwards the store-maintenance thread sweeps hourly. The first pass that removes anything writes `sessions/.delegated-retention.json`; the TUI and the desktop sidebar (`delegated_cleanup_notice` on `GET /v1/desktop/sessions`) show ONE plain notice, once per store, and every later removal is silent (log only). `lop sessions cleanup --delegated-max-age-hours N` overrides the window for one run. Both keys are launch-time maintenance (scope "new launch").
  - **Value holds and the store audit**: a hold is a per-session statement that outranks every automatic removal — the age/count/byte limits, the delegated record pass, and the scratchpad content pass. Record one with `lop sessions hold <id-or-unique-prefix> --reason TEXT [--kind evidence|source-of-truth|operator]`; list them with `lop sessions holds [--json]`; release one with `lop sessions unhold <id-or-unique-prefix> --reason TEXT`, which writes a `hold-release` row to `sessions/.cleanup-log.jsonl`. Holds live in `sessions/.session-holds.json` and are read fail-closed: an unreadable or corrupt file refuses every removal until it is repaired, and a blank `--reason` is refused on both hold and release (a release is the decision that lets retention reap the conversation, so it needs a why). The three commands work in full but are NOT listed in `lop sessions --help` yet: their visible help prose needs the i18n translation and independent-audit wave, so this section is the canonical syntax reference until that lands. Every session removal now writes a receipt with the session's contents (`transcript_bytes`, `pad_bytes`/`pad_entries`, `bytes`, `entries`, `origin`, `last_activity_at`) BEFORE it removes anything; a removal whose receipt cannot be written does not happen. A bounded census (`sessions/.session-census.json`, refreshed by the launch-time store-maintenance pass) diffs the store against the previous launch and the cleanup log: a directory or pad that changed with no removal row is reported as `unaccounted-removal` / `unaccounted-content-removal` in the same log with its last-known contents. The first pass after upgrading only writes the baseline.
  - The former `session_retention_*` ceilings are removed on the first `lop` launch (backup written beside `config.yml`, stamp in `.migrations`), and `session.reap_unused: false` is WRITTEN in both its spellings and kept: the current code ignores it, but any older runtime still able to start on the machine reads it as its opt-out. Loading a config never migrates it.

`conversation_length`, `detail_length`, and `max_learnings_history` remain readable for compatibility but are deprecated and do not govern the current compaction engine.

`config edit` is best for scalar top-level values. Edit nested mappings with `config open`, preserve the top-level `version`, `metadata`, and `values` structure, then start a new session for model, retry, skill-index, or MCP startup changes.
