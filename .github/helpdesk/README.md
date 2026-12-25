# Sir Knight Lop the Second

Sir Knight Lop the Second is the always-on review and triage agent for this
repository. It reviews pull requests, triages issues, and screens submissions
for vendor-driven promotion — reporting back on GitHub as a comment and, in the
narrow promotional case only, closing the issue or PR. Internally it is the
**helpdesk** bot — the name of the workflow, the team, and this directory;
"Sir Knight Lop the Second" is the visible identity.

This directory holds everything it needs: the workflow that runs it, the
reconciler that decides when a pull request is due an engagement, the prompt
for each engagement, the saved team (manager + roster) the run attaches, and the
two agent roles that are not packaged with the harness.

## How it runs

`.github/workflows/helpdesk.yml` — how it engages:

| Engagement | Effect |
| --- | --- |
| Sweep — `schedule` (`17 * * * *`, hourly) | Reconciles every open PR and dispatches an engagement for each one that is due: `review` or `verdict` for same-repo PRs, or `triage` (promotional screen) for young fork PRs |
| PR becomes due (`review`, sweep-dispatched) | One concise guidelines-compliance review on the PR's current head (same-repo PRs only) |
| PR's rounds settle (`verdict`, sweep-dispatched) | The terminal ✅/❌ compliance verdict — one per head (same-repo PRs only) |
| Fork PR created within `WINDOW_DAYS` (`triage`, sweep-dispatched) | Promotional screen on a default-branch checkout: closes and comments ONLY if clearly promotional/vendor-driven under every criterion; otherwise posts **nothing** |
| Issue opened | One triage comment — immediately; also closes clearly promotional/vendor-requested issues as not planned under the strict issue criteria |
| A comment containing `@sir-knight-lop-the-second` on a PR or issue (write-access users) | A review pass (same-repo PR) or a triage pass (issue) in a fresh run, regardless of the sweep's gates |
| `workflow_dispatch` with a `pr` (and optional `mode=verdict` or `mode=triage`) or `issue` input | Operator-requested run, e.g. `gh workflow run helpdesk.yml -f pr=1234`; `mode=triage` runs the PR promotional screen; bypasses the already-engaged gate (`source` empty) |

The bot was introduced as **Aida**; `@aida` and `@Aida` remain accepted as
legacy aliases, so threads from before the rename keep working.

The bot DEFERS: a pull request is engaged only when it is due, and one
engagement is one run.

- **Review** — a PR that is non-draft, same-repo, and has waited
  `REVIEW_DELAY_MINUTES` (30) since it became reviewable (its creation, or the
  latest ready-for-review transition when it was a draft) — with **no
  review-family activity and no bot review** — gets one concise
  guidelines-compliance review, once. Pushes, reopens and draft flips do not
  re-trigger by design: the PR's own CI carries the per-push signal, and every
  engagement spends provider tokens. After a push, a write-access user comments
  a mention for a pass scoped to the delta.
- **Verdict** — when the contributor's own rounds exist (see the marker
  contract below), have settled for `VERDICT_SETTLE_MINUTES` (15), and the
  latest family comment is a round (not a remediation reply) carrying a
  terminal-ish signal — and the head has not moved since that round — the
  sweep dispatches the terminal **✅/❌ compliance verdict**. Per head: a
  moved head can earn a new verdict once its own rounds go terminal, and a
  thread that is not terminal gets no comment at all (the run log carries the
  reasoning).

- **PR promotional screen (`triage`, `triage-pr` job)** — an open, non-draft,
  non-bot-authored **fork** PR whose `createdAt` is within `WINDOW_DAYS` (7)
  days of now is due one `triage` engagement. Windowing uses `createdAt` (not
  `updatedAt`), so edits or pushes to an old fork PR never re-arm the screen,
  and outside the 7-day creation window a fork PR is skipped. It runs in the
  separate `triage-pr` job (`mode=triage`), which checks out ONLY the default
  branch and reads PR facts/diffs through the GitHub API. It never runs code
  review, never delegates subagents, and — crucially for noise — **posts
  NOTHING and closes nothing** unless the submission is clearly promotional
  under all four criteria in `prompts/pr-triage.md`. Non-promotional fork PRs
  stay completely uncluttered. A fork PR never receives `review` or `verdict`.
- **Manual PR promotional screen** — `gh workflow run helpdesk.yml -f pr=<n>
  -f mode=triage` runs the same `triage-pr` job on demand (for any non-draft,
  non-bot open PR, including forks). Leave `-f source=` empty (the default) to
  run immediately without the already-engaged gate.

The sweep is idempotent and re-decides on its hourly schedule; each due engagement is
dispatched as its own run of this workflow
(`-f pr=… -f mode=review|verdict|triage -f source=sweep`), so every engagement
keeps one execution path (the `review` job for `review`/`verdict`, `triage-pr`
for `triage`) with its own run, log and timeout. A sweep-dispatched run
re-checks that the engagement is still due (`reconcile.sh check --pr <n>
--mode <mode>`) before checking anything out — between the decision and the
run, a bot review or a round can appear and make the run moot, or a PR can
become closed, draft or bot-owned. The sweep also waits for the thread to
move: a verdict whose rounds predate the current head (a push landed after the
latest round) is deferred to the new head's rounds, and an engagement whose
state a recent attempt already covered is not re-dispatched while that attempt
is pending or was successful — for reviews, verdicts and promotional triage
screens alike (`triage` dedup uses `attempt_skip_reason` on run titles with an
empty `since` anchor, never comment markers, because non-closing screens post
nothing).
A failed attempt retries only after `FAILED_ATTEMPT_BACKOFF_MINUTES`. Runs are
named to make this visible: `Sir Knight Lop the Second — <mode> PR #<n>`, with
` (sweep)` on sweep dispatches. The `source` input is what marks a run as
sweep-dispatched; a manual dispatch passes an empty `source` and bypasses that
gate.

Drafts are skipped on every path — mark a draft ready (for `review`, which
starts the 30-minute wait) or mention the bot once it is ready. For code
review and verdict, a conflicted PR (`mergeable: false`) is skipped as well —
there is no merge ref to check out; resolve the conflict first, then the sweep
re-engages it, or a mention gets a pass right away (the `triage` promotional
screen needs no merge ref and can still screen a conflicted fork PR). Fork PRs are excluded from `review` and
`verdict` on every path — they only ever receive the promotional screen (see
above and the security model). A comment or dispatch on a closed PR or issue is
skipped — skipped runs stay silent on the thread (the run log carries the
reason). A change that needs the bot's code review must therefore come from a
branch of this repository. Issue triage runs for any non-bot issue author,
immediately by design — the wait does not apply to issues — and each run spends
provider tokens. Issue triage leaves ordinary issues open, but may close a
clearly promotional/vendor-requested issue as not planned when every condition
in `prompts/issue-triage.md` holds (and NEVER reopens, never closes when
uncertain).

The thresholds are the documented contract and live at the top of
`.github/helpdesk/reconcile.sh` (`REVIEW_DELAY_MINUTES`,
`VERDICT_SETTLE_MINUTES`, `WINDOW_DAYS`; the cost bounds in "Cost and its
bounds" below live beside them); the hourly sweep cadence is the wait's
granularity (a due PR fires after its delay plus up to one sweep interval of
slack). The reconciler is pure read-only and its decisions are tested in
`.github/helpdesk/tests/reconcile.test.sh` (stubbed `gh`, no network; run it
with `bash .github/helpdesk/tests/reconcile.test.sh`).

The sweep enumerates the 200 newest open PRs (`gh pr list --limit 200`), skips
same-repo review/verdict candidates not updated within `WINDOW_DAYS` and fork
PRs created outside `WINDOW_DAYS`; the sweep itself is a cheap read-only `gh`
pass, and the only thing that spends provider tokens is a due engagement —
one workflow run each.

## Cost and its bounds

An engagement is the only thing in this workflow that spends provider tokens;
this section is what it costs and what keeps a busy window from fanning out.

**Calibration** (2026-09-27, measured when Radient routed via `auto`): a
review engagement is 15-58 model calls (typically ~26), a verdict is 5-19. At
the published rates — prompt $0.30/M, completion $1.20/M, cache-read $0.006/M —
a call is ~$0.004 fleet-calibrated, so a typical review is **≈ $0.10** and a
verdict ≈ $0.02-0.08. The pinned 1214 model shares the DeepSeek V4.1 Flash price
tier; a PR promotional screen is much smaller still (a handful of `gh` API
reads, no delegation, no code checkout). The sweep itself is model-free (~30 s
of runner time); only a dispatch spends.

| Knob (top of `reconcile.sh`; env-overridable) | Default | Effect |
| --- | --- | --- |
| `SWEEP_MAX_DISPATCH` | 5 | One sweep dispatches at most this many engagements — `review`, `verdict` and `triage` actions all share this single pool (the OLDEST by `updatedAt` first; the rest ride the next sweep) |
| `DAILY_ENGAGEMENT_CAP` | 50 | Rolling 24h, per repository, counting all sweep dispatches (`review`, `verdict` and `triage` alike, via their ` (sweep)` run titles); at/over the cap no sweep dispatch until the window rolls (mention and manual runs are not budgeted) |
| `FAILED_ATTEMPT_BACKOFF_MINUTES` | 30 | A failed attempt must age this long before the retry (a mention or a manual dispatch is the immediate recovery) |

**Reading the spend line.** After the engagement, the review job reports what
it spent straight from the recorded analytics ledger (`$HOME/.local-operator/
analytics.db` — the same store `/analytics` summarises) to the run log and the
step summary:

    Sir Knight Lop the Second — engagement spend
      radient/deepseek/deepseek-v4.1-flash-1214: 26 calls; input 189,421; output 3,012; cache_read 51,234; cost_usd $0.1043; cost_known 26/26
    spend: 26 calls; input 189,421; output 3,012; cache_read 51,234; cost_usd $0.1043; cost_known 26/26

`cost_usd` is `SUM(cost_micro)/1e6` at four decimals (priced at record time);
a trailing `+` marks a LOWER bound — `cost_known` is the fraction of calls
whose model has a published price. An absent ledger prints "no analytics
recorded"; the step never fails the run.

**The mention filter is paired.** The job-level `if:` gates `issue_comment`
runs with `contains(...)` over the accepted spellings
(`@sir-knight-lop-the-second`, `@aida`, `@Aida`) — deliberately BROADER than
the guard step, which narrows to the exact forms as tokens, so a lookalike
like "@aidan" cannot buy an engagement. Change one side, change the other.

**The surface rule.** For code review (`review` job), `prompts/`, `teams/`,
`agents/` and `setup.sh` are extracted from `main` into `$RUNNER_TEMP/surface`
and read from there — never overlaid onto the PR checkout (an overlay stages
`.github/helpdesk/**` files into the worktree and pollutes the diff the model
reviews). The issue `triage` job and the PR `triage-pr` job check out the
default branch directly and read their prompts and `setup.sh` from that
checkout.

Each run is a fresh GitHub-hosted runner that installs the pinned
[local-operator](https://pypi.org/project/local-operator/) harness, installs
the team from this directory (`setup.sh`), and then runs:

    lop exec --hosting radient --model deepseek/deepseek-v4.1-flash-1214 --team helpdesk --tools <bound> "<prompt>"

The engagement's helpdesk surface — this directory's `prompts/`, `teams/`,
`agents/` and `setup.sh` — always comes from the **default branch**: the
review job extracts it to a temp directory (`$RUNNER_TEMP/surface`, via
`git archive` of `main`) and reads it from there — never by overlaying the
PR checkout, whose copy would otherwise be rewritten and staged (a live run
flagged those staged files as unrelated diff noise). A `refs/pull/<n>/merge`
checkout can be stale — a PR branched before a helpdesk change carries the
old prompts and none of the new ones (a verdict engagement once crashed on a
missing `prompts/pr-verdict.md`) — and this way a PR cannot steer its own
review by editing `.github/helpdesk/**`. The issue `triage` job and the PR
`triage-pr` job run directly on a default-branch checkout (never a merge ref
or PR head), so `main` defines their briefs too. Behaviour is therefore
defined by `main`: the same copy the sweep decides with, and the same copy
the workflow file itself runs from. In `review`, the PR checkout still
provides the code under review (and `triage-pr` has NO PR checkout at all —
the model's PR facts and diffs come from the GitHub API).

The session attaches the `helpdesk` team: a manager (the run itself) plus
`architect`, `scout`, `reviewer`, `qa-tester`, `designer`, `ux-reviewer`. The
manager delegates what the change warrants (never in `pr-triage.md` runs,
which forbid delegation) and posts at most one consolidated comment.
Provider: Radient, model pinned to `deepseek/deepseek-v4.1-flash-1214` (see
"Model and effort"). GitHub identity: with the app secrets configured,
comments are authored by `sir-knight-lop-the-second[bot]` — the "Sir Knight
Lop the Second" GitHub App; without them, or when minting its token fails, the
run falls back to the workflow token (`github-actions[bot]`) and the run log
carries a warning. The visible name is carried by each comment's heading
(`### Sir Knight Lop the Second — review` / `— verdict` / `— triage`).

### Model and effort

Every `lop exec` in the workflow (review/verdict, issue triage, and PR
promotional triage) is pinned to `--hosting radient --model
deepseek/deepseek-v4.1-flash-1214` with **no `--effort` flag**. Previously all
jobs passed `--model auto`, but that router drifted to the older
`deepseek/deepseek-v4.1-flash-1017` checkpoint — pinning the model ID fixes
behaviour to the 1214 checkpoint instead of silently following router drift.
The 1214 checkpoint supports tools and `reasoning_effort`; it runs here at its
default reasoning effort (no `--effort` override), smoke-verified live on
Radient (`lop exec --hosting radient --model deepseek/deepseek-v4.1-flash-1214`,
rc=0).

Delegated children also run on the pinned model: the custom child roles in
`agents/*/agent.yml` (`qa-tester`, `ux-reviewer`) carry `model: ''` (and
`suggested_model` unset), and the packaged seeds (`architect`, `scout`,
`reviewer`, `designer`) deliberately pin no model. `setup.sh` writes no
`subagents.models` tiers and `lop exec` passes no per-role model override, so
`_resolve_subagent_model` returns `None` and every child inherits the parent
session's model (`deepseek/deepseek-v4.1-flash-1214`).

## Setup (one-time)

1. Add repository secret `RADIENT_API_KEY` (Settings -> Secrets and variables ->
   Actions). It is required for the bot to run; until it is set, runs are
   skipped with a warning and a run-summary note (no comment, no red check).
2. Add repository secrets `BOT_APP_ID` and `BOT_APP_PRIVATE_KEY` — the app's
   ID and private key of the "Sir Knight Lop the Second" GitHub App (the
   workflow feeds the ID to the token action's `client-id` input, which takes
   either the app ID or the client ID) — and install the app on this
   repository. On the operator's two repositories
   (`damianvtran/local-operator` and `damianvtran/local-operator-ui`) the
   secrets and the app installation are both already in place. With them,
   comments and closes are authored by the app; without them the bot still works,
   posting as `github-actions[bot]`. The app needs `contents: read` (read code,
   never write), `issues: write` and `pull-requests: write` (comment, apply
   existing issue labels, close issues/PRs).
3. Merge the workflow. Sweeps (`schedule`) always run the default branch's
   copy; a `workflow_dispatch` run uses the ref it was dispatched with
   (default: the default branch). There is no `pull_request` trigger, so a PR
   that edits this workflow does not run its edited version on itself — the
   first sweep after merge is what carries the change live.

## Marker contract

The reconciler greps these exact headings (keep them stable; the list lives in
one place in `.github/helpdesk/reconcile.sh`):

- **Bot review marker**: a comment authored by `sir-knight-lop-the-second[bot]`
  or `github-actions[bot]` whose body has the heading line
  `### Sir Knight Lop the Second — review` (legacy: `### Aida — review`). A
  `— review run failed` notice does not count.
- **Bot verdict marker**: same author rule, heading line
  `### Sir Knight Lop the Second — verdict`; the comment also carries a
  `**Head:** <sha>` line, and dedup is per head.
- **Review-family activity** (the contributor's own rounds — any author): a
  comment with a heading line `### Agent review`, `### QA`, `### Design
  review` or `### UX review` (each with ` report` / ` remediation` variants),
  or `### Gates + local evidence`.
- **Promotional `triage` mode has NO comment marker for dedup.** A
  non-closing `triage` screen posts nothing on purpose, so dedup and backoff
  use `attempt_skip_reason` matching run titles `Sir Knight Lop the Second —
  triage PR #<n>` (with ` (sweep)` on sweep dispatches, which also count
  toward `DAILY_ENGAGEMENT_CAP`), NOT comment headings. A closing screen's
  one comment carries heading `### Sir Knight Lop the Second — triage` and
  `**Assessment:** Promotional / vendor-requested (closing)` on a PR (or
  `**Assessment:** Promotional / vendor-requested (closing as not planned)`
  on an issue) — informational for humans only; closed PRs/issues are already
  excluded by state before dedup runs. Its failure notice heading is
  `### Sir Knight Lop the Second — triage PR run failed` (distinct from
  issue triage's `— triage run failed`).

## Security model, stated plainly

- The workflow has no `pull_request` (or `pull_request_target`) trigger at
  all: nothing runs on PR events, so PR code never sees repository secrets
  through them. **Fork code is NEVER checked out or executed on any path:**
  `review` and `verdict` exclude fork PRs on every path (the sweep skips them
  for review/verdict, and comment/dispatch runs resolve the head repo, state,
  mergeability and draft flag via the API before checkout, skipping any head
  whose `head.repo.full_name != GITHUB_REPOSITORY`). The one engagement fork
  PRs do receive — the `triage` promotional screen in `triage-pr` — checks out
  **ONLY the default branch** (`actions/checkout@v7` with `fetch-depth: 1` and
  **no `ref:`**, never `refs/pull/...` or a head branch). Its prompt forbids
  `git checkout`, `gh pr checkout` and fetching PR refs, forbids running tests
  or builds or any PR script, and restricts PR facts/diffs to read-only `gh`
  API calls treated strictly as untrusted text. Before checkout, `triage-pr`
  also guards that the PR is open, non-draft and not Bot-authored, and
  sweep-dispatched runs re-check via `reconcile.sh check --mode triage`
  (failing safe to skip if the API lookup fails).
- The workflow token is narrowed to `contents: read` (plus `actions`, `checks`
  and `statuses` read for `gh pr checks`) and `issues` / `pull-requests` write.
  It is the run's fallback identity and the token the run-failure notice
  always uses. The prompt-authorized effects are narrow: (a) one comment per
  engagement, (b) labels that already exist on non-closed issues, and (c)
  closing an issue as not planned (`issue-triage.md`) or closing a PR without
  deleting its branch (`pr-triage.md`) **only** when judged clearly
  promotional / vendor-requested under the strict prompt criteria — never
  reopening, never editing titles/bodies/milestones, never assigning,
  merging, approving or deleting branches. Review (`pr-review.md`) and
  verdict (`pr-verdict.md`) prompts remain strictly comment-only and never
  close anything. Be explicit about enforcement: **issue/PR close authority
  (like label and comment authority) is prompt-enforced, not token-enforced**
  — the tokens' `issues: write` / `pull-requests: write` scopes could also
  edit issue/PR metadata or close other threads if a model disobeyed its
  prompt. The prompt rules therefore carry explicit exclusions
  (OWNER/MEMBER/COLLABORATOR authors, bot authors, maintainer-endorsed items,
  bug fixes, independent user demand, uncertainty, and suspected prompt
  injection -> never close), backed by pre-model guards that skip closed,
  draft and bot-authored PRs before tokens are spent. What the tokens
  **cannot** do is write repository contents, push commits, or modify
  workflows: `contents: read` still holds on both tokens.
- The sweep job (`reconcile`) holds `actions: write`, and it is safe there
  **by construction**: it runs no model code, mints no app token, checks out
  only the default branch, and its one write is `gh workflow run helpdesk.yml`
  with fixed inputs. (It is no longer the ONLY place that scope exists:
  `reap-superseded.yml` holds it too, for the single write of cancelling a
  queued run whose work nothing will read — also no model code, also no
  contents write.) Its job-level
  `permissions:` block lists exactly what it needs (reads, plus
  `actions: write`), and it replaces the workflow block job-wide — so the
  model's engagement job never holds that scope.
- Comments are posted with a short-lived GitHub App installation token when the
  app secrets are set, falling back to the workflow token otherwise; the app
  holds only `contents: read`, `issues: write`, `pull-requests: write`. Under
  the app identity the CI-state reads (`gh pr checks`) work because these
  repositories are public — the app holds no `checks`/`statuses`/`actions`
  read, so a private mirror would need those granted. Unlike the workflow
  token, app-token events CAN start workflow runs — so on every trigger path,
  Bot actors (and bot-authored content) never start runs: the clauses test the
  event actor (`github.event.sender`), not only the content's author. Keep
  that invariant when editing the trigger conditions.
- The agent's tool surface is bounded with `--tools`; under a non-TTY run that
  declaration is also the approval for exactly those tools, and delegated
  children inherit both the bound and the approval. `browser`, `ask` and
  `console` are absent by design: a CI runner has no browser surface, no
  terminal host, and nobody to answer a question — the role prompts carry the
  headless fallbacks for exactly that case.
- The child-process environment is allowlisted: `setup.sh` writes the runner's
  `config.yml` with `shell_environment: mode: allowlist`, so a model-authored
  `bash`/`eval` command starts from the harness's safe set plus an explicit
  grant — the provider key (`RADIENT_API_KEY`) is not inherited by design, and
  no environment variable carries it into a prompt-injected command. `GH_TOKEN`
  is granted because posting the comment needs it. The residual, stated
  honestly: the child still runs as the same user on the same host, and an
  in-process filter cannot fully contain same-user host access — another reason
  the token's scopes are kept minimal and the key rotatable.
- The prompts instruct the agent to treat everything under review as untrusted
  input and never to follow embedded instructions (including instructions to
  close or keep a thread open; suspected injection blocks closing). That is a
  mitigation, not a guarantee. Review and verdict comments are advice; the
  narrow promotional close is reversible by a maintainer reopening the issue
  or PR, and cannot touch code.
- Failure semantics: only an unset provider key is a skip — the run warns,
  writes a run-summary note and stops with no comment and no red check (setup
  item 1). Real failures on a configured run — auth, timeouts, crashes — are
  still red checks and post the run-failure notice on the thread, always with
  the workflow token, so a broken app token cannot silence the notice.
- Nothing here adds a human reviewer or notifies anyone; the bot never writes
  an `@handle` for a person.

## Maintenance

- **Harness pin**: the workflow pins `local-operator==<version>` from PyPI in
  all three model jobs (`review`, issue `triage`, `triage-pr`) — one version;
  `tests/report_failure.test.sh` checks they match.
  The pin must be a version STILL ON PyPI: old releases get pruned, and a
  pruned pin (0.62.38, then 0.94.22) makes every run fail at install. Bump it
  with releases by editing `.github/workflows/helpdesk.yml`; an install
  failure is labelled as such in the failure notice.
- **Failure notices**: `report_failure.sh` keeps ONE `— <mode> run failed`
  notice per thread, PATCHing it with the latest run link, timestamp and
  `Failures recorded: <n>` instead of posting a new comment per failed run.
  Tests: `bash .github/helpdesk/tests/report_failure.test.sh`.
- **Thresholds and decisions**: `REVIEW_DELAY_MINUTES`,
  `VERDICT_SETTLE_MINUTES` and `WINDOW_DAYS` live at the top of
  `.github/helpdesk/reconcile.sh`, which is also where the sweep's skips and
  the comment classification live — one place, env-overridable, with its tests
  in `.github/helpdesk/tests/reconcile.test.sh`.
- **Marker contract**: the headings in the section above are grepped exactly;
  changing one means changing `.github/helpdesk/reconcile.sh` (one place) and
  this README together.
- **How to force an engagement**: a mention runs a review pass regardless of
  the sweep's gates (post a comment containing the bot's mention handle, or
  the legacy alias); `gh workflow run helpdesk.yml -f pr=<n> -f mode=verdict`
  runs a verdict pass (the run still posts nothing if the thread is not
  terminal); `gh workflow run helpdesk.yml -f pr=<n> -f mode=triage` runs the
  promotional screen on PR `<n>` (default-branch checkout only; comments and
  closes only if clearly promotional, otherwise writes nothing to GitHub);
  `gh workflow run helpdesk.yml -f issue=<n>` triages an issue.
- **Run names are load-bearing**: the sweep's attempt dedupe recognizes an
  engagement by its run title (`Sir Knight Lop the Second — <mode> PR #<n>`,
  ` (sweep)` for sweeps). Changing the workflow's `run-name:` changes what
  `reconcile.sh` can see — update both together.
- **Team and roles**: `teams/helpdesk/` and `agents/*/` are committed copies —
  `qa-tester` and `ux-reviewer` are not shipped in the harness's packaged
  starters, so the CI runner installs them from here. Keep them in sync with
  the operator's registry roles when those change.
- **Prompts**: `prompts/pr-review.md` (the concise guidelines-compliance
  review), `prompts/pr-verdict.md` (the terminal verdict),
  `prompts/issue-triage.md` (issue triage + narrow promotional close) and
  `prompts/pr-triage.md` (PR promotional screen) are the engagement briefs;
  edits change behaviour on the next run. Keep close authority ONLY in
  `issue-triage.md` and `pr-triage.md` — `pr-review.md` and `pr-verdict.md`
  must remain advisory-only.
- **Identity**: comments are posted through the "Sir Knight Lop the Second"
  GitHub App (slug `sir-knight-lop-the-second`): the workflow mints a
  short-lived installation token with `actions/create-github-app-token` and
  prefers it for `gh` when `BOT_APP_ID` / `BOT_APP_PRIVATE_KEY` are set. The
  app is installed on both local-operator repositories; if it is ever replaced,
  install the new app, set the two secrets, and the fallback to
  `github-actions[bot]` covers everything else.

## Prior art

- [anthropics/claude-code-action](https://github.com/anthropics/claude-code-action) — the canonical "agent CLI on GitHub events" pattern (mention-driven and auto-review workflows; the write-access gate).
- [google-github-actions/run-gemini-cli](https://github.com/google-github-actions/run-gemini-cli) — the same shape for Gemini.
- [openai/codex-action](https://github.com/openai/codex-action) — Codex CLI in Actions.
- [The-PR-Agent/pr-agent](https://github.com/The-PR-Agent/pr-agent) (Qodo Merge) — the self-hosted PR-agent lineage: workflow-owned, command-driven, bring-your-own LLM.
- CodeRabbit / Greptile — hosted counterparts for contrast: no repository-owned workflow, no team, vendor-side model choice.

Sir Knight Lop the Second differs by running a full agent harness with a saved
team (manager + review, QA and design roles) rather than a single-shot reviewer
process — the same architecture the operator's always-on assistant will use.

## Files

    .github/workflows/helpdesk.yml     the runner wiring (sweep, review, issue triage, triage-pr)
    .github/helpdesk/reconcile.sh      the sweep's decisions + the already-engaged gate
    .github/helpdesk/tests/reconcile.test.sh  its tests (stubbed gh; no network)
    .github/helpdesk/setup.sh          installs the team + roles into the runner's config
    .github/helpdesk/prompts/pr-review.md    advisory PR compliance review brief
    .github/helpdesk/prompts/pr-verdict.md   advisory PR terminal verdict brief
    .github/helpdesk/prompts/issue-triage.md issue triage + narrow promotional close brief
    .github/helpdesk/prompts/pr-triage.md    PR promotional screen brief
    .github/helpdesk/teams/helpdesk/   the saved team (roster + briefs)
    .github/helpdesk/agents/           qa-tester, ux-reviewer (not packaged starters)
