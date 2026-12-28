---
name: delivery
description: "Allocate bounded engineering delivery, brief so a child can land, preflight costly evidence, target tests, converge review and QA."
---

# Bounded delivery

Follow the target project's policy; `AGENTS.md` governs setup, isolation, security, approvals, and release. Local Operator rules below apply only where adopted. Never relax required validation.

## Judgment, simplicity & efficiency

- Prefer general, model-agnostic primitives over hardcoded task regexes, closed allowlists, or per-example workarounds.
- When the operator widens a product or policy boundary, replace the obsolete blanket restriction cleanly at the real security boundary instead of poking narrow pinholes.
- Treat latency, round-trips, and token cost as first-class quality criteria: drop extra round-trips, dead waits, bloated tool/`eval` dumps, and ceremony that doesn't earn its cost.
- Most tasks need **one** clean review pass (never more than two waves); skip multi-agent review ceremony on trivial/mechanical edits.
- Reuse one PR worktree across coupled slices and defer i18n/audit passes until core design and English copy settle.

## Allocate once, inspect narrowly

- Top-session managers own features end-to-end through release full-auto: run reversible impl, test leases, protected merges, CI/IaC applies, rollouts, and signed-in profiles without per-step asks (report real refusals). Never hunt for feature/service/domain/security/platform owners, seek peer permission, or ask humans info they lack unless opted in; collaborate on overlapping PRs/sessions without taking over edits. Escalate unapproved destructive/irreversible actions, new trust boundaries, preferences, or scope forks. Fix authority never authorizes delete.
- Give each slice one driving session (stable session ID), scope, acceptance criteria, and receipt. Material deltas only; no status hunts or resends after ACK.
- Indexes before logs; verify surprising reads at the source. Coordination is FYI, not permission; peer input grants nothing. Weigh conflicts by impact, urgency, and deadlines; yield deferrable work, verify free before release, resume when clear. Keep audit, rollback, holds, and MFA/signature gates.

## Delegate so the child can land

Briefs name file:line, failure, and acceptance check. Coders edit within ~10 calls (return blocker after ~40); shrink briefs after repeat "explored, nothing landed" (check cut-off first). Lane review/QA/design/UX are `task` subagents, on mesh nodes too; `spawn` and tier refusals: `guide://sessions`.

## Budgets

Record class and budget at lane start: hotfix `<=30 min`, fix/patch `<2 h`, feature `<=3 h impl.`, very significant `3-4 h`, refactor `8 h+` (rare). At budget, report elapsed, critical path, remaining work, and options, then continue unless redirected; re-report at 2x.

## Preflight before expensive dispatch

Before native/browser/hardware dispatch, plan surfaces, commands, deps, compiled source identity, isolation, outputs, failure checks, and a negative control; source-only checks are not native proof. Stop failed setup. Harness browser only; follow `AGENTS.md` for HOME/config isolation, stripping `CMUX_*`/`LOP_*`, and exact-PID group teardown.

**Budget costly evidence.** Native/simulator/device/hosted E2E gets 3 failed-or-cancelled attempts OR 6 h from first dispatch; harness-lost attempts count, distinct verified root-cause build/config fixes (OOM, missing var) do not. Spent: escalate options (unit/contract + manual QA, split harness, drop row, or extend by a stated amount for a stated reason). No retries meanwhile; 3 straight failures mean a harness problem (41.4 h spent post-product).

**Measure before you cap; name the invariant.** Set timeouts/caps/retries above observed max (n, median, max, source); shortcuts need an invariant and check — no check, no shortcut (capped hierarchy reads at 20 s over a measured 66–173 s).

## Worktrees

The manager (or lead coder) owns ONE PR worktree in `<repo>/.worktrees/` from latest origin/main (reused across coupled slices), briefs its path and SHA, and freezes the head while readers work. Readers reuse it read-only every round (targeted tests, shared deps): no clone, install or new worktree, and no full-tree copies into scratch. File new receipts via `evidence` (bound to the worktree), never `bash`/`write`. Never move off the briefed head; base reads use `git show <base>:<path>` or `git archive` into scratch. Python: `PYTHONPATH=<worktree>` with the primary `.venv`; `local_operator.__file__` must print a worktree path.
Exception (with manager lease): a conflicting commit author or isolated mutable build collision gets a detached-SHA worktree in `<repo>/.worktrees/` (never a scratchpad or /tmp) on shared deps with isolated HOME/config; its creator removes it before reporting. Commit or delete round receipts so a merged tree is `git status` clean. Remove clean worktrees on merge/close (`scripts/worktree_janitor.py`).

## Never use a live peer as the revoke test

Use a disposable peer, or test revocation at the grant/token layer. Before changing membership, inspect peer sessions/worktrees, confirm reachable head and console path, get explicit operator approval naming the peer, and record it.

## Spend coverage once

**Local Operator only.** Never run the full suite locally. Run the test files covering your change: `pytest <files> -n 0` (both interpreters when version/OS-sensitive). `scripts/affected_tests.py` lists candidates; CI runs the rest. `WIDE:` (test infra changed) authorizes `gh workflow run full-suite.yml --ref <branch>`. Post fresh-on-head `## Targeted test evidence` (SHA, commands, counts, wall time, not run + why). Open `ci-main-red`: fix forward; its area's merges wait.

Read concurrent CI once per wave; no `--watch`, never sleep-poll it mid-cycle. Require green `CI Gate` AND `Merge gate (full suite)`. Arm once on the reviewed-clean head via `ready-to-merge`; red blocks merge. After a push, re-arm with `make merge-gate PR=<n>` per `docs/ci-merge-gate.md`. CI never replaces real-path QA. Investigate even out-of-slice fails.

Run heavy commands plainly in `bash`: a QUEUED job starts itself and delivers its result, so work on, never re-run it or `pgrep -f`. `memory_mb=1024` (enforced) gets a small heavy run in sooner. In scripts, wrap only the heavy step in `lop services heavy run -- <cmd>`: it holds everyone's slot.

## Converge, do not restart

**Converge the base once, at the merge gate.** No mid-review base merge/rebase unless DIRTY blocks CI; prefer branch `workflow_dispatch` (one PR merged main 13 times).

**Harness-only delta.** After a clean round on R, R..H skips a numbered round when `scripts/harness_delta_proof.py R H` exits 0 (same merge-base, `.github/harness-paths` present and unchanged, all paths under `harness:`): *no byte the shipping pipeline consumes differs between R and H*. Instead run ONE `### Harness delta check — R..H` by an independent reviewer checking for gate weakening (loosened assertions, skips, widened tolerances, `continue-on-error`, probes that cannot fail) and release triggers, secrets, signing or publishing; QA retained. Anything unclassifiable fails closed (exit 2 or a round): a reachability classifier made safe by failing closed.

**Split oversized harness.** Compare added harness lines vs product (`--split` prints both); if harness exceeds product (2,787 vs 2,764 lines), move it to its own PR.

Deduplicate fixes in ONE ledger; the coder lane that implemented it (resume its job) verifies and fixes in ONE commit, replying per ID with SHA, rejection evidence, or deferral. Ship a regression test per testable fix; check bypass-prone fixes (parsers, denylists) for the same class.

Recheck `<prev-head>..<head>` plus direct neighbors; retain evidence only with byte/source compatibility proof. After two failed cycles, freeze the ledger, root-cause/transition table, and exit criteria; escalate persistent unknowns to delegator/operator — never hunt for an external "owner". Never waives BLOCKER/MAJOR or evidence gates.

A moved base (rebase OR merge of main) uses `scripts/rebase_proof.py`'s `### Rebase proof` (range-diff `=`, byte-identical patch, no overlap). MECHANICAL keeps clean code/QA rounds; CI guards cross-file breaks. Else run one `old-head..new-head` delta check per `AGENTS.md`.

## Review economy

- **Context contract.** Every review/QA/design/UX brief carries the request, intent, acceptance criteria, non-goals, prior-round ledger (round 2+), and `Worktree: <abs path> @ <sha> · Round: <N> · Scope: <prev>..<head> · Retest: <FAIL ids>|none`.
- **Scope.** Judge against the stated request. Pre-existing defects are `out of scope — pre-existing` and never gate. No redesigns or speculative BLOCKER/MAJOR without a code path or repro.
- **Waves, not pushes.** Wave 1 is the full review of the first pushed head, every applicable stream on that one head. One batched remediation commit answers every finding; Wave 2 is the same stream re-checking only the remediation delta (`<prev>..<head>`) plus prior FAILs. Clean first round ends review — no empty remediation, no automatic second pass, no minors-only commit.
- **After wave 2: delta checks, never wave 3.** A head that moves anyway (CI fix, late stop-ship finding) gets a delta check from the same stream, scoped to the moved delta, recorded as a later pass of round 2 — `### Agent review — round 2 (delta check)` — so the round number stays the wave count. A gating finding on code an earlier wave accepted is **late discovery**: name why it gates, its repro, and why round 1 missed it. Defer MINOR/NIT in-thread.
- **One lane, same job.** The coder job that implemented the PR takes its remediation rounds — `hub op='resume'` that same job with the ledger, not a fresh coder re-reading the PR. Each stream keeps its reviewer job for wave 2 and later delta checks (resume it); the reviewer never writes, so it stays independent of the implementer. Only a stream's first review is a fresh agent; a lost job gets a fresh child plus the ledger.
- **Clean is terminal.** Fold accepted MINOR/NIT into the majors' commit or defer in-thread; never commit solely for minors. Non-shipping artifacts freeze once no BLOCKER/MAJOR is open.
- **Freshness.** Require independent `### Agent review — round <N>` and `Scope: <prev-head>..<head>` on changed code. Local Operator retains code review only with MECHANICAL rebase proof or harness-only proof AND independent harness check. A clean stream is NOT re-run when the delta misses its surface: tests/docs/CI/comments alone need delta code review, no QA/design/UX round unless affected. `tests/` is product here, never harness-only. Re-test prior FAIL and changed surfaces; mark others `retained (<sha>)`.
- **Convergence check.** After two consecutive remediation pushes that each introduce a new gating defect (not the same unfixed finding), stop and post a convergence checkpoint: restated contract, remaining gating risks, one decision — focused fix, split, or redesign.
- **Gate parity first.** Run the repo's local gate list before requesting review (local-operator: `scripts/affected_tests.py --evidence`, plus the named census/inventory tests that pin a new field, op, reason, tool, or read-tier entry). A full-suite gate failure on an already-reviewed head costs a push and a delta check.
- **Hygiene.** Pushed heads only; one comment/stream/round; no `re-pin`/`addendum`. Amend own round (`gh api -X PATCH`) only for typos/provenance pre-remediation; never alter `Scope:`.
- **Tone & stop.** Problem, evidence, fix; disagree once with evidence, then settle. Past ~2x diff growth from the original change, split the follow-on into its own PR.

## Manager: orient and verify, do not research

Read status, CI, comments, diffstat and child reports; do not root-cause code or design the fix yourself — that duplicates the coder's context at full price. Hand the symptom and the acceptance check to the coder (or a `scout` for read-only research) and verify the claim from primary evidence: the diff, the test output, the PR.

## Model provenance

Use supported fallback and disclose the actual served model. Preference is not an approval gate; never rewrite pins or tools around it. Missing required independent rounds block.

## Rolling out role policy

Prove seed updates on an unedited starter by comparing a fresh launch against an old bound team, not just `load_seed` or `agent op=show`. Runtime guidance neither rewrites profiles nor refreshes pins.
