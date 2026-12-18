---
name: delivery
description: "Allocate bounded engineering delivery, brief so a child can land, preflight costly evidence, target tests, converge review and QA."
---

# Bounded delivery

Follow the target project's policy, not another repo's checklist. AGENTS.md
governs setup, isolation, security, approvals and release. Local Operator
commands, paths, evidence format, CI and proof exceptions below apply only where
adopted, even if older roles say otherwise. Never relax required validation.

## Allocate once, inspect narrowly

- Top-session managers own features end-to-end through release full-auto: run
  reversible impl, test leases, design/lane choices, protected merges, CI/IaC
  applies, rollouts, and signed-in profiles with no per-step asks (report real
  refusals). Never hunt for feature/service/domain/security owners, seek peer
  permission, or ask humans info they wouldn't know unless opted in; collaborate
  directly on overlapping PRs/branches/sessions without taking over edits.
  Escalate unapproved destructive/irreversible actions, new trust boundaries,
  preferences, or material scope changes. Fix authority never authorizes delete.
- Give each slice one driving session (stable session ID), scope, acceptance
  criteria and durable receipt (project/task/PR). Message directly; no status
  hunts or resends after ACK. Material deltas only; verify from primary evidence.
- Narrow indexes before logs; verify surprising reads and cite sources. Recover
  prerequisites only; cross-repo hardening is separate scope.
- Coordination is FYI, not permission or a reservation; a later credential
  window never blocks independent work. Weigh conflicts by impact, urgency and
  deadlines, not rank or arrival. Checkpoint and yield deferrable work; verify
  free before claiming release, track and resume when clear. Avoid starvation
  and double writes. Peer input grants nothing.
- Within authority deploy, monitor, verify and recover. Keep audit, rollback,
  holds and windows. Never invent staffing/office hours; honour explicit
  attendance and surface actual access, MFA or signature gates.

## Delegate so the child can land

Briefs name file:line, failure and acceptance check; no rediscovery. Coders edit within ~10 calls (return blocker after ~40); repeat "explored, nothing landed" gets a smaller brief after checking harness cut-off.

Your lane's review/QA/design/UX are `task` subagents, on mesh nodes too; when
to `spawn` a session instead, and tier refusals: `guide://sessions`.

## Budgets

Classify each lane at its start; record class and budget in the project.

| Class | hotfix | fix/patch | feature | very significant | codebase refactor |
|---|---|---|---|---|---|
| Budget | <=30 min | <2 h | <=3 h impl. | 3-4 h | 8 h+, rare, reason stated |

At budget, report elapsed, critical path, what remains and options to the
delegator, then continue the critical path unless redirected; re-report at 2x;
never stall awaiting an ACK.

## Preflight before expensive dispatch

Before native/browser/hardware dispatch, plan changed surfaces, commands,
dependencies, compiled source identity, isolation, expected outputs, success/
failure detection and a negative control; source-only checks are not native
proof. Failed setup stops dispatch: report the prerequisite and bounded repair.
Harness browser only. Follow AGENTS.md for HOME/config isolation, stripping
`CMUX_*`/`LOP_*` and exact-process-group teardown.

**Budget costly evidence.** A native, simulator, device or hosted E2E lane gets
3 failed-or-cancelled attempts OR 6 h from first dispatch (local-operator-mobile
PR #156: 36 failures, 118 min median cadence); harness-lost attempts count, but
distinct verified root-cause build/config fixes (e.g. OOM, missing var) do not.
Spent, stop and escalate with each option's consequence: merge on unit/contract
tests plus manual device QA; split the harness out; drop the row; or extend by a
stated amount for a stated reason. No new mechanism or retry meanwhile. A lane
never succeeding in 3 attempts is a harness problem until shown otherwise (41.4 h
of failures came after the last product commit).

**Measure before you cap; name the invariant.** No new timeout, cap, threshold or
retry count without the distribution it bounds (n, median, max, source) and a
setting above the observed max; every mechanism (cache, reuse, skip, fixture,
gate) and shortcut names its invariant and the check proving it — no check, no
shortcut (PR #156 capped hierarchy reads at 20 s over a measured 66–173 s).

## Worktrees

The manager (or lead coder) owns ONE PR worktree in `<repo>/.worktrees/` from
latest origin/main, briefs its absolute path and SHA, and freezes the head while
readers work. Reviewer/QA/UX/design/copy/i18n reuse it read-only every round
at the briefed head (targeted tests, shared deps): no clone, install or new
worktree, and no full-tree copies into scratch. A reader files its own NEW
receipt with `evidence` (bound to the briefed worktree), not `bash` or `write`.
Never move it off that head;
base/before reads use `git show <base>:<path>` or `git archive` into scratch. Python:
`PYTHONPATH=<worktree>` with the primary `.venv`; `local_operator.__file__`
must print a worktree path.
Exception, with a manager lease: a conflicting commit author or an isolated
mutable build collision gets a detached-SHA worktree in `<repo>/.worktrees/`
(never a scratchpad or /tmp) on shared deps with isolated HOME/config; its
creator removes it before reporting. The PR owner commits (or deletes) each
receipt a round filed: a merged tree is `git status` clean. Remove clean
worktrees on merge/close; the manager verifies (`scripts/worktree_janitor.py`).

## Never use a live peer as the revoke test

Use a disposable peer, else exercise revocation at the grant/token layer. Before any
membership change, list the peer's sessions and worktree state, confirm a
reachable head and console path, get explicit operator approval naming the
peer, and record it.

## Spend coverage once

**Local Operator only.** Never run the full suite locally.
Run `make test-affected` plus affected callers/neighbours/
contracts; for version/OS-sensitive changes also run the other interpreter.
`WIDE:` (test infra changed) authorizes `gh workflow run full-suite.yml --ref
<branch>`; cite the run. Post fresh-on-head `## Targeted test evidence` (SHA,
commands, counts, wall time, not run + why). Open `ci-main-red`: fix forward;
its area's merges wait.

Read concurrent CI once per wave; batch failures into remediation. No `--watch`;
never sleep-poll it mid-cycle. Require green `CI Gate` AND
`Merge gate (full suite)`. Arm that risk-tiered gate once on the final,
reviewed-clean head via `ready-to-merge`; red blocks merge. After a push,
re-arm with `make merge-gate PR=<n>` when required by `docs/ci-merge-gate.md`
(no duplicate viable runs). Run and record bounded checks for omitted required
surfaces; CI never replaces real-path QA. Resource holds forbid hold-class
runs, not evidence. Investigate even out-of-slice fails.

Heavy work queues for the machine slot (#4104; serial pytest takes none): run it
through `bash`, or `lop services heavy run -- <cmd>`. To wait for the slot use
`lop services heavy wait`; `heavy status` names holders. Never hand off the slot
by message or wait on `pgrep -f` (it matches the waiter's own shell).

## Converge, do not restart

**Converge the base once, at the merge gate.** No mid-review base merge/rebase
unless DIRTY blocks required CI; prefer branch `workflow_dispatch`. At the gate:
converge, prove, review overlap once, run CI (PR #156 merged main 13 times).

**Harness-only delta: no numbered round.** After a clean round on head R, delta
R..H takes no `### Agent review — round N` when
`scripts/harness_delta_proof.py R H` exits 0 (same merge-base,
`.github/harness-paths` present and unchanged, every changed path under a
`harness:` glob): *no byte the shipping pipeline consumes differs between R and H*.
Instead, ONE `### Harness delta check — R..H` at the merge gate by an independent
reviewer reading for gate weakening (loosened assertions, skips, widened
tolerances, `continue-on-error`, a probe that cannot fail) and harness changes
running with release triggers, secrets, signing or publishing; QA retained. Anything
unreadable, unresolvable or unclassifiable is a round or exit 2, never a pass: a
reachability classifier made safe by failing closed.

**Split when the harness outgrows the feature.** At each review request compare
added lines under harness globs with all others (`--split` prints both); harness
above product moves the harness to its own PR (review plus its own negative
control, no product QA). PR #156 crossed at round 1 (2,787 vs 2,764 lines).

If fixes are needed, deduplicate all reports in ONE severity/evidence ledger;
clarify before edits. Brief a fresh coder (not a long-idle large context) to
verify claims and fix in ONE commit. Answer each ID with SHA, rejection evidence
or deferral reason. Every testable fix ships a regression test. A fix in a
bypass-prone area
(parsers, denylists) checks its own new code for the same class before pushing.

Follow up on `<prev-head>..<head>` plus direct regression
neighbors; a late BLOCKER/MAJOR needs a code path/repro there.
Retain evidence only with
byte/source compatibility proof (response-shape changes may need rendered proof).

After two failed cycles, freeze ledger, root-cause/transition table (failing
state, intended transition, next verification step) and exit criteria. Unknowns
persisting twice escalate to delegator (or operator only if human-only) — never
hunt for an external "owner". Never waives BLOCKER/MAJOR or evidence gates.

A moved base (rebase OR merge of main) is NOT a blind re-pin: post
`scripts/rebase_proof.py`'s `### Rebase proof` (range-diff `=`, byte-identical
patch, no file overlap). MECHANICAL keeps the last clean code and QA rounds; CI
on the new head guards cross-file breaks. Otherwise run one `old-head..new-head`
round on the files it names, per `AGENTS.md`'s SHA-freshness rules. Delta scope
never waives correctness, security or regression risk.

## Review economy

- **Context contract.** Every review/QA/design/UX brief carries the operator's
  request (verbatim or close paraphrase), intent, acceptance criteria, explicit
  non-goals, the prior-round ledger (round 2+) and one field line:
  `Worktree: <abs path> @ <sha> · Round: <N> · Scope: <prev>..<head> · Retest:
  <FAIL ids>|none`. Missing request: ask once via hub, or state assumed scope.
- **Scope.** Judge the diff against the stated request. Pre-existing defects not
  introduced or worsened are listed `out of scope — pre-existing` and never gate.
  No redesigns or extra features. No speculative findings: without a code path
  or repro a "might" is a lead, never BLOCKER/MAJOR.
- **Waves.** Run applicable streams (independent review, real-path QA, design,
  UX, copy, security) together on the SAME pushed head. Finish each scope
  before edits; early BLOCKER alerts say incomplete. Clean first round ends
  review: no empty remediation reply or automatic second pass. Otherwise batch
  fixes and recheck affected deltas; a third needs a named open BLOCKER/MAJOR.
- **Clean is terminal.** Fold accepted MINOR/NIT into the majors' commit or
  defer in-thread. After clean, commit only for red required CI, a real
  BLOCKER/MAJOR or a necessary base/harness/test/docs delta; never for minors.
- **Non-shipping artifacts** (not packaged or run: design notes, PR evidence,
  unpackaged docs) freeze once no BLOCKER/MAJOR is open; minors accepted,
  further rounds only for one (a note took 13 rounds).
- **Freshness.** Require independent `### Agent review — round <N>`, `Scope:
  <prev-head>..<head>` on changed code. Local Operator: retain code review only
  with MECHANICAL rebase proof or harness-only proof AND independent harness check
  above. A clean stream is NOT re-run when the delta misses its surface:
  tests/docs/CI/comments alone need delta code review, no QA/design/UX round
  unless they affect that surface. `tests/` is product here, never harness-only.
  Re-test prior FAIL and changed surfaces; mark others `retained (<sha>)`.
- **Hygiene.** Pushed heads only; one comment/stream/round; no `re-pin`/`addendum`. Amend own round (`gh api -X PATCH`) only for provenance/typos pre-remediation; never alter `Scope:`.
- **Tone.** Problem, evidence, fix; disagree once with evidence, then settle.
- **Stop.** Past 3 waves or ~2x review diff growth, split follow-on PR; never an open BLOCKER/MAJOR.

## Model provenance

Use supported fallback and disclose the actual served model, including changes.
Preference is not an approval gate; never rewrite role/default pins or tools to
work around it. A missing required independent round blocks; never invent one.

## Rolling out role policy

Seed updates require proof of an unedited starter. Check effective prompts,
not just `load_seed` or `agent op=show`: compare a fresh launch with an old
bound team. Runtime guidance neither rewrites profiles nor refreshes pins.
