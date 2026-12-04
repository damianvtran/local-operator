# OSWorld 2.1 (offline-82) Benchmark Results — 2026-12

Complete, zero-exclusion evaluation of stock **`local-operator`** across all **82/82** tasks in the pinned OSWorld 2.1 offline split (`offline (test_v2_offline_no_internet.json)`, manifest SHA-256 `a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257`) using three open-weight frontier models (**246 total scored episodes**, **$496.40** total logged model-token spend).

> **Primary data artifact:** Every headline number, comparison row, pilot aggregate, and per-task entry below is derived directly from [`results_v21_offline82_2026_12.json`](results_v21_offline82_2026_12.json) (generated `2026-12-04` UTC) and its embedded official XLANG leaderboard snapshot (`updatedAt: 2026-12-01`, 57 rows). For the scoring contract (`binary=1` only on exact upstream `1.0`), apparatus rules, and historical v2.0/v2.1 campaign records, see [`README.md`](README.md), [`TAKEOVER_V21_2026_10_25.md`](TAKEOVER_V21_2026_10_25.md), and [`BASELINE_V21_O37_2026_11_20.md`](BASELINE_V21_O37_2026_11_20.md).

## 1. Executive Summary & Key Takeaways

On long-horizon real-desktop workflows, `local-operator` establishes a **Pareto-superior cost-to-accuracy frontier** using strictly open-weight models and zero task-specific prompts or heuristics:

- **`DeepSeek-V4.1-Flash-1017` — 60.0× lower cost than `GPT-5.6 Sol (max)` with +3.61 pp higher binary accuracy:** Scores **31.71%** strict binary (26/82) and **64.19%** mean partial for **$18.62 total** across all 82 tasks (**$0.23/task mean**, **$0.20 median**, **96.86%** weighted prompt cache hit rate), versus official `GPT-5.6 Sol (max)` at 28.10% binary / 64.13% partial for $1,116.72 ($13.62/task on `v2026.08.08 offline`). Against `Sai w/ Claude Opus 5` ($14.34/task on `v2.1 full`), that is **63.1× lower cost per task**.
- **`Kimi K3.1 Pro` (`v0.117.13`, single clean pass, 0 transport/413/VM provisioning errors — no infra replay wave required) — beats `Claude Opus 5 (medium)` on the exact same `v2.1 offline` split at 5.0× lower cost than `Sai w/ Claude Opus 5`:** Scores **37.80%** strict binary (31/82) and **68.19%** mean partial at **$2.86/task mean** (**$2.01 median**, $234.44 logged total, **92.85%** cache hit rate; see Section 5.1 for the `task_048` unlogged-telemetry upper bound and Section 5.2 for `task_019` upstream OpenRouter HTTP 429 and `task_048` `missing_outcome`). On the exact same `v2.1 offline` split, this exceeds official `Claude Opus 5 (medium)` (37.18% binary / 66.25% partial, +0.62 pp binary / +1.94 pp partial) and `Claude Opus 5 (xhigh)` (34.67% binary), while costing **5.0× less per task** than `Sai w/ Claude Opus 5` ($14.34/task, 41.67% on `v2.1 full`) and **4.8× less** (+9.70 pp binary) than `GPT-5.6 Sol (max)`.
- **`MuseSpark 1.3 ($6 cap)` — matched open-weight parity under a hard spend cap:** Scores **31.71%** strict binary (26/82) and **61.90%** mean partial at **$2.97/task** ($243.35 total, **96.58%** cache hit rate). Eleven tasks hit the `$6.00` cap mid-flight; across the **65/82** uncapped completed tasks, the non-headline completed-only diagnostic reaches **38.46%** binary (25/65) and **71.00%** partial — tracking XLANG's uncapped official `MuseSpark 1.3 (max)` (39.25% binary / 69.56% partial on `v2.1 full`).
- **Cross-model oracle union (non-headline upper bound):** Taking the best per-task outcome across the three open-weight arms yields **38/82 (46.34%)** binary and **78.84%** mean partial (18 tasks passed by all three arms; 5 unique to Kimi, 4 unique to MuseSpark, 2 unique to DeepSeek).

### Complete 82/82 Arm Summary (`v2.1 offline`, zero tasks excluded)

| Arm (`local-operator` version) | Scored | Strict Binary (all 82) | Mean Partial (all 82) | Completed-Only Diag. (Bin / Part) | Total Cost | Mean / Med / p90 Cost | Mean / Med Wall | Mean Reqs | Cache Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kimi K3.1 Pro** (`v0.117.13`) | 82/82 | **37.80%** (31/82) | **68.19%** | 43.06% (31/72) / 77.40% | $234.44 | $2.86 / $2.01 / $6.35 | 1656.4 s / 1426.8 s | 129.6 | **92.85%** |
| **DeepSeek-V4.1-Flash-1017** (`v0.117.10`) | 82/82 | **31.71%** (26/82) | **64.19%** | 38.10% (24/63) / 74.03% | $18.62 | $0.23 / $0.20 / $0.43 | 2161.0 s / 1721.7 s | 201.4 | **96.86%** |
| **MuseSpark 1.3 ($6 cap)** (`v0.117.10`) | 82/82 | **31.71%** (26/82) | **61.90%** | 38.46% (25/65) / 71.00% | $243.35 | $2.97 / $2.78 / $6.01 | 1840.6 s / 1622.6 s | 159.4 | **96.58%** |
| *Cross-model oracle union (diagnostic, not a single arm)* | 82/82 | *46.34% (38/82)* | *78.84%* | — | $496.40 (3 arms) | — | — | — | — |

*Note on strict scoring:* Binary passes count only exact upstream `1.0`. Non-completed episodes (wall timeout, budget cap, or error) remain in the denominator as scored; they are never excluded from headline accuracy.

### Visual Summary

![OSWorld 2.1 Cost vs. Binary Accuracy Pareto Frontier](figures/osworld21-pareto-cost-accuracy.svg)

![OSWorld 2.1 Binary Accuracy and Mean Partial Score Comparison](figures/osworld21-leaderboard-comparison.svg)

## 2. Complete Comparison Against Official OSWorld 2.1 Leaderboard

Reference entries below come from the sealed XLANG leaderboard snapshot embedded in [`results_v21_offline82_2026_12.json`](results_v21_offline82_2026_12.json) (`updatedAt: 2026-12-01`, 57 total rows, source `https://osworld-v2.xlang.ai/static/data/leaderboard/official-results.json?v=leaderboard-minimax-m31-flash-v11`). Because published entries span multiple splits (`v2.1 offline` = 82 tasks, `v2.1 full` = 108 tasks, `v2026.08.08 offline` = 82 tasks, `v2026.08.08 full` = 108 tasks) and differ in binary thresholds and model classes, every row carries its exact release, split, type, and disclosed cost.

### 2.1 Accuracy & Partial Score Comparison (Split-Disclosed)

| System / Model | Type | Release & Split | Reasoning / Setting | Binary Accuracy | Mean Partial | Avg Cost / Task | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Claude Opus 5 (max) | Official e2e | `v2.1 offline` (82) | max · batch tool | 48.65% | 79.20% | Undisclosed | Same offline split |
| NVIDIA NOCA w/ Claude Opus 5.5 | Self-reported agent | `v2.1 full` (108) | max planner/assessor, high exec | 44.44% | 83.00% | Undisclosed | GUI + terminal + a11y |
| Darwinx w/ Claude Opus 4.8 | Agent | `v2.1 full` (108) | max (no thinking) · 450 steps | 44.44% | 75.97% | Undisclosed | Binary threshold `>= 0.99` (`MiniMax M3.1 Flash`: `>= 0.999999`; `local-operator` & others: exact `1.0`) |
| Claude Opus 5 (max) | Official e2e | `v2.1 full` (108) | max · batch tool | 44.33% | 77.67% | Undisclosed | Full 108 split |
| Sai w/ Claude Opus 5 | Agent | `v2.1 full` (108) | max · 500 steps | 41.67% | 79.38% | $14.34 | $1,548.72 total (108 tasks) |
| Claude Opus 5 (high) | Official e2e | `v2.1 offline` (82) | high · batch tool | 39.74% | 70.55% | Undisclosed | Same offline split |
| MuseSpark 1.3 (max) | Official e2e | `v2.1 full` (108) | max · batch tool | 39.25% | 69.56% | Undisclosed | Open-weight reference (uncapped) |
| **`local-operator` · Kimi K3.1 Pro** | Open-weight agent | **`v2.1 offline` (82)** | max · stock hybrid (`v0.117.13`) | 37.80% | 68.19% | **$2.86** | **31/82 strict** · 0 transport/413/VM provisioning errors (no infra replay wave; §5.1–5.2 note `task_019` 429 & `task_048` `missing_outcome`) · 5.0× cheaper than Sai |
| Claude Opus 5 (medium) | Official e2e | `v2.1 offline` (82) | medium · batch tool | 37.18% | 66.25% | Undisclosed | Same offline split |
| Claude Opus 5 (xhigh) | Official e2e | `v2.1 offline` (82) | xhigh · batch tool | 34.67% | 72.03% | Undisclosed | Same offline split |
| **`local-operator` · DeepSeek-V4.1-Flash-1017** | Open-weight agent | **`v2.1 offline` (82)** | max · stock hybrid (`v0.117.10`) | 31.71% | 64.19% | **$0.23** | **26/82 strict** · $18.62 total · 60× cheaper than GPT-5.6 Sol max |
| **`local-operator` · MuseSpark 1.3 ($6 cap)** | Open-weight agent | **`v2.1 offline` (82)** | max · stock hybrid (`v0.117.10`) | 31.71% | 61.90% | **$2.97** | **26/82 strict** · 11 tasks hit $6 cap mid-flight |
| GPT-5.6 Sol (max) | Official e2e | `v2026.08.08 offline` (82) | max · batch tool | 28.10% | 64.13% | $13.62 | $1,116.72 total (82 tasks) |
| MiniMax M3.1 Flash | Self-reported e2e | `v2026.08.08 full` (108) | adaptive · batch tool | 26.85% | 62.01% | Undisclosed | 2-run average; binary threshold `>= 0.999999` (XLANG metadata) |
| Claude Opus 5 (low) | Official e2e | `v2.1 offline` (82) | low · batch tool | 22.08% | 60.34% | Undisclosed | Same offline split |
| MuseSpark 1.2 (xhigh) | E2E | `v2.1 full` (108) | xhigh · batch tool | 15.84% | 44.08% | Undisclosed | Prior MuseSpark generation |

### 2.2 Strict All-82 vs. Completed-Only Diagnostics (Non-Headline)

To prevent any ambiguity between headline accuracy and post-hoc filtering, completed-only numbers are always separated from all-82 headline scores. They measure accuracy conditional on reaching normal agent termination without a wall timeout, hard spend cap, or provider/runner error:

| Arm | Strict All-82 Binary | Strict All-82 Partial | Completed Tasks (`n`) | Completed-Only Binary | Completed-Only Partial | Completed Subset Mean Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `local-operator` · Kimi K3.1 Pro | **37.80%** (31/82) | **68.19%** | 72/82 | 43.06% (31/72) | 77.40% | $2.66 |
| `local-operator` · DeepSeek-V4.1-Flash-1017 | **31.71%** (26/82) | **64.19%** | 63/82 | 38.10% (24/63) | 74.03% | $0.24 |
| `local-operator` · MuseSpark 1.3 ($6 cap) | **31.71%** (26/82) | **61.90%** | 65/82 | 38.46% (25/65) | 71.00% | $2.42 |

Notice two small details in the non-completed tasks: on `DeepSeek-V4.1-Flash-1017`, two non-completed tasks (`task_030` wall timeout and `task_063` failed after finishing work) still satisfied the evaluator at exact `1.0` (so strict `26/82` includes 2 passes outside the 63 completed tasks); similarly on `MuseSpark 1.3 ($6 cap)`, `task_046` passed at exact `1.0` despite hitting wall timeout (so strict `26/82` = `25` completed passes + `1` wall-timeout pass).

### 2.3 Cost-Disclosed Leaderboard Rows (Pareto Frontier)

Most official v2.1 rows omit API spend (`estimatedCostUsd: null`). Table 2.3 lists all **14** cost-disclosed `500`-step rows from the 2026-12-01 XLANG snapshot (omitting the 13 lower step-budget `150`/`300`-step v2.0 paper ablation rows, all strictly Pareto-dominated at `<= 13.0%` binary and `>= $0.80/task`); across the entire cost-disclosed snapshot, `local-operator` occupies the full low- and mid-cost Pareto frontier:

| System / Model | Release & Split | Reasoning / Budget | Binary | Partial | Total Est. Cost | Avg Cost / Task | Cost Ratio vs. DeepSeek-V4.1-Flash | Cost Ratio vs. Kimi K3.1 Pro |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`local-operator` · DeepSeek-V4.1-Flash-1017** | `v2.1 offline` (82) | max · stock hybrid | 31.71% | 64.19% | $18.62 | $0.23 | 1.0× | 0.08× |
| **`local-operator` · Kimi K3.1 Pro** | `v2.1 offline` (82) | max · stock hybrid | 37.80% | 68.19% | $234.44 | $2.86 | 12.6× | 1.00× |
| **`local-operator` · MuseSpark 1.3 ($6 cap)** | `v2.1 offline` (82) | max · $6 cap | 31.71% | 61.90% | $243.35 | $2.97 | 13.1× | 1.04× |
| Sai w/ Claude Opus 5 | `v2.1 full` (108) | max · 500 steps | 41.67% | 79.38% | $1,548.72 | $14.34 | 63.1× | 5.02× |
| GPT-5.6 Sol (max) | `v2026.08.08 offline` (82) | max · batch tool | 28.10% | 64.13% | $1,116.72 | $13.62 | 60.0× | 4.76× |
| GPT-5.6 Sol (xhigh) | `v2026.08.08 offline` (82) | xhigh · batch tool | 24.63% | 60.60% | $849.96 | $10.37 | 45.6× | 3.63× |
| GPT-5.6 Sol (high) | `v2026.08.08 offline` (82) | high · batch tool | 20.00% | 56.03% | $679.32 | $8.28 | 36.5× | 2.90× |
| GPT-5.6 Sol (medium) | `v2026.08.08 offline` (82) | medium · batch tool | 17.56% | 49.01% | $379.08 | $4.62 | 20.4× | 1.62× |
| GPT-5.6 Sol (low) | `v2026.08.08 offline` (82) | low · batch tool | 7.32% | 29.63% | $189.00 | $2.30 | 10.1× | 0.81× |
| GPT-5.6 Sol (none) | `v2026.08.08 offline` (82) | none · batch tool | 3.41% | 16.43% | $96.12 | $1.17 | 5.2× | 0.41× |
| Claude Opus 4.7 (max, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 13.90% | 49.10% | $3,870.00 | $35.83 | 157.8× | 12.53× |
| GPT-5.5 (xhigh, paper 500-step) | v2.0 paper (108) | batch tool · 500 steps | 13.00% | 49.50% | $2,750.00 | $25.46 | 112.1× | 8.91× |
| Claude Sonnet 4.6 (medium, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 9.30% | 33.90% | $1,550.00 | $14.35 | 63.2× | 5.02× |
| Claude Sonnet 4.6 (max, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 8.30% | 41.50% | $2,410.00 | $22.31 | 98.3× | 7.81× |
| MiniMax M3 (enabled, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 4.60% | 22.30% | $258.78 | $2.40 | 10.6× | 0.84× |
| Kimi 2.6 (enabled, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 4.60% | 22.10% | $708.00 | $6.56 | 28.9× | 2.29× |
| Qwen 3.7-Plus (thinking, paper 500-step) | v2.0 paper (108) | standard · 500 steps | 2.80% | 21.50% | $411.56 | $3.81 | 16.8× | 1.33× |

*Per-task derivation:* `Sai w/ Claude Opus 5` reports `costPerTaskUsd: 14.34` (`$1,548.72 / 108`) directly. `GPT-5.6 Sol` offline rows report total `estimatedCostUsd` across the 82-task offline split (divided by 82 above); historical 500-step paper rows report total `estimatedCostUsd` across the 108-task full corpus (divided by 108 above).

## 3. Architecture & Generalizable Harness Engineering Attribution

Every result in this report was produced by **stock `local-operator` running natively inside the target Ubuntu VM** (target-resident hybrid runtime) — combining standard shell/file/code execution with desktop GUI inspection and actuation over a local MCP server, without task-specific prompts, hand-crafted app wrappers, or benchmark-only shortcuts.

| Release / PR | Commit | Subsystem | Generalizable Improvement | Observed Benchmark Impact |
| --- | --- | --- | --- | --- |
| **PR #4783** | `6ace199282a0` | `compaction/pruning.py`, `session/session.py`, `evaluation/*` | Generalized stale visual frame sweeping to `captured_frame` streams and stamped evaluation captures while preserving the cached prompt prefix. | Sustained **92.85%–96.86%** weighted prompt cache hit rates across 130–201 average requests/task; prevented visual context blow-up. |
| **PR #4784** | `b5afa553158e` | `evaluation/completion_verifier.py`, `harness/verifier.py`, `scripts/run_episode.py` | Upgraded completion verifier with visual inspection, `bwrap` user-namespace isolation, per-round frame sweeps, and hard `--max-usd` spend enforcement. | Caught unfinished UI/file state before declaring completion and enforced exact per-episode spend caps (`$6` on MuseSpark, `$10` on Kimi/DeepSeek). |
| **PR #4785** | `11311a3ac4bc` | `evaluation/desktop_mcp.py`, `evaluation/guest_worker.py` | Added target-resident desktop MCP server and SDK guest worker running inside the guest OS alongside stock `local-operator`. | Eliminated host-to-guest RPC serialization overhead and enabled seamless CLI + GUI hybrid execution inside one native agent loop. |
| **PR #4794** (`v0.117.10`) | `2c029a21cc96` | Release cut | Shipped PRs #4783–#4785 as `v0.117.10`. | Executed complete 82/82 arms for `DeepSeek-V4.1-Flash-1017` (`31.71%` at `$0.23/task`) and `MuseSpark 1.3 ($6 cap)` (`31.71%` / `38.46%` uncapped). |
| **PR #4800** | `651af14a0fdc` | `session/session.py`, `evaluation/guest_worker.py`, `harness/wip_checkpoint.py` | Snapped HTTP 413 wire-payload budget before hitting provider request limits, hardened guest-worker retries, and quieted non-git WIP checkpoint clearing. | Eliminated transport/413/VM provisioning errors completely: `Kimi K3.1 Pro` ran all 82 tasks with **0 transport/413/VM provisioning errors (no infra replay wave required)**; the only non-loop runner/upstream exits were `task_019` (upstream OpenRouter HTTP 429) and `task_048` (`status="error"`, `terminal_reason="missing_outcome"`). |
| **PR #4801** (`v0.117.13`) | `dd5b339ccfad` | Release cut + `compaction_threshold_tokens=140000` | Shipped PR #4800 as `v0.117.13`, paired with `140,000`-token proactive compaction threshold on long trajectories. | Delivered single-clean-pass `Kimi K3.1 Pro` result: **37.80%** strict binary, **68.19%** partial, mean input tokens reduced to **8,107,416** (vs. 18,654,922 on DeepSeek / 13,641,790 on MuseSpark). |

**Why these changes transfer directly to everyday `local-operator` use:** None of these six PRs contain OSWorld task IDs, application-specific heuristics, or benchmark prompt templates. Stale-frame sweeping keeps long browser/desktop automation sessions fast and cheap for every user; wire-budget snapping prevents 413 crashes in long coding or multimodal sessions; `compaction_threshold_tokens=140000` caps runaway context growth; and visual completion verification improves end-of-turn reliability on any desktop or UI workflow.

## 4. Ablations & Model Screening Pilots

Before committing compute to full 82-task runs, five bounded screening and compaction-ablation waves were executed and recorded in `ablation_and_screening_pilots`:

| Pilot / Probe Wave | Tasks (`n`) | Strict Binary | Mean Partial | Completed (`n`) | Completed Binary / Partial | Total Cost | Mean / Med Cost | Mean Wall | Mean Reqs | Cache Hit | Non-Completed Breakdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pilot10-hy4-v1` | 10/10 | 20.00% (2/10) | 45.69% | 7/10 | 28.57% / 55.70% | $13.58 | $1.36 / $1.19 | 2576.1 s | 149.4 | 96.92% | wall_timeout=3 |
| `pilot10-muse13-v2` | 10/10 | 20.00% (2/10) | 66.16% | 6/10 | 33.33% / 79.44% | $31.44 | $3.14 / $1.71 | 2118.9 s | 142.8 | 96.94% | error=1, wall_timeout=3 |
| `probe-compact-muse13` | 4/4 | 0.00% (0/4) | 43.00% | 3/4 | 0.00% / 57.33% | $27.90 | $6.98 / $7.34 | 4118.9 s | 346.5 | 95.19% | budget_cap=1 |
| `pilot5-glm54-v1` | 5/5 | 20.00% (1/5) | 51.32% | 4/5 | 25.00% / 64.16% | $20.18 | $4.04 / $4.63 | 1251.6 s | 150.8 | 96.27% | failed=1 |
| `pilot5-kimi31-v1` | 5/5 | 60.00% (3/5) | 93.04% | 5/5 | 60.00% / 93.04% | $7.22 | $1.45 / $1.60 | 1025.1 s | 75.2 | 94.17% | none |

**Key pilot takeaways:**

1. **Model selection for `v0.117.13` (`pilot5-kimi31-v1` vs. `pilot5-glm54-v1`):** On the matched 5-task screening slice, `pilot5-kimi31-v1` (`Kimi K3.1 Pro`) completed **5/5** tasks with **60.00%** binary (3/5) and **93.04%** mean partial at **$1.45/task** mean (mean wall 1025.1 s), whereas `pilot5-glm54-v1` scored 20.00% binary (1/5) and 51.32% partial at $4.04/task with 1 failed episode. Similarly, `pilot10-hy4-v1` trailed at 20.00% binary / 45.69% partial with 3 wall timeouts. `Kimi K3.1 Pro` was therefore promoted to the full 82-task `v0.117.13` run.
2. **Compaction ablation (`probe-compact-muse13` and `task_081`):** On the baseline `musespark-1.3-cap6` arm (without a 140k compaction threshold), `task_081` exhausted its `$6.00` cap at **`$6.01`** (`$6.0114`, `29.7M` input tokens) with **`0.0000`** partial score. In the 4-task `probe-compact-muse13` compaction probe (aggregate stored in the JSON: `0/4` binary, `43.00%` overall partial, `3/4` completed at `57.33%` partial, `$27.90` total across 4 hard tasks), the campaign probe ledger recorded `task_081` dropping from **`$6.01` → `$3.21`** while improving partial completion from **`0.00` → `0.75`** (*provenance note:* the sealed JSON stores only the 4-task probe aggregate for `probe-compact-muse13`, not per-task probe rows; the `$3.21` / `0.75` pair is reported transparently from the campaign probe ledger). Promoting `compaction_threshold_tokens=140000` to the full `Kimi K3.1 Pro` arm held mean input tokens to 8,107,416 across all 82 tasks and lifted `task_081` to `0.9000` partial (completed, `$7.92`, `95.91%` cache hit).

## 5. Honest Limitations, Split Caveats & Failure Taxonomy

### 5.1 Split, Model-Class & Accounting Caveats

- **Offline (82) vs. Full (108) split:** All three `local-operator` arms evaluate the complete 82-task `v2.1 offline` manifest (`test_v2_offline_no_internet.json`). The 26 live-internet tasks in `v2.1 full` (108 tasks) were not run here, so comparisons against `v2.1 full` entries (`Sai`, `NOCA`, `Darwinx`, `MuseSpark 1.3 max`) and `v2026.08.08` entries (`GPT-5.6 Sol`, `MiniMax M3.1 Flash`) are cross-split references, not matched-corpus ties. Only `Claude Opus 5` (`v2.1 offline`) shares the exact 82-task offline split. Note that `v2.1 offline` is **not** fixture-free: it includes the self-hosted GitLab task `task_026`, which was executed and scored on all three arms (`partial`: Kimi `0.4894`, DeepSeek `0.5000`, MuseSpark `0.5000`).
- **Open-weight models only:** Every `local-operator` arm used open-weight models via OpenRouter or DeepSeek direct. Closed Western frontier APIs (`Claude Opus 5`, `GPT-5.6 Sol`) were not run inside `local-operator` in this campaign, so this report does not claim to beat `Claude Opus 5 (max)` on raw headline accuracy (`48.65%` vs. `37.80%` on `v2.1 offline`).
- **Cost accounting boundary & `task_048` unlogged-telemetry sensitivity:** Reported costs reflect model-token API spend tracked by the runner across the final scored 82-task bundle per arm. They exclude AWS EC2 `m5.2xlarge` instance compute, scorer-side overhead, and prior screening pilots or `v0.117.10` infra replays. Notably, the `v0.117.13` `Kimi K3.1 Pro` arm required **zero** infra replays (`full82-kimi31-v1` + `gitlab-026-kimi31` only, with **0 transport/413/VM provisioning errors**; `task_019` hit an upstream OpenRouter HTTP 429 and `task_048` exited with `status="error"`, `terminal_reason="missing_outcome"`).
  - *Unlogged telemetry on `task_048` (`missing_outcome`):* `task_048` exited with `status="error"`, `terminal_reason="missing_outcome"` after `5,895.0 s` on `Kimi K3.1 Pro` and `4,092.9 s` (`4092.87 s`) on `DeepSeek-V4.1-Flash-1017`, so `outcome.json` was not written and logged spend/requests/tokens are `$0.00` / `0` / `0`. Even under a worst-case conservative upper-bound sensitivity crediting the full per-task `$10.00` `max_usd_cap` to `task_048`, `Kimi K3.1 Pro` total spend is **`<= $244.44`** (**`<= $2.98/task`**, still **`>= 4.8×` cheaper** than `Sai w/ Claude Opus 5` `$14.34/task`), and `DeepSeek-V4.1-Flash-1017` total spend is **`<= $28.62`** (**`<= $0.35/task`**, still **`>= 39.0×` cheaper** than `GPT-5.6 Sol (max)` `$1,116.72`; or **`<= $19.05`** / **`58.6×` cheaper** crediting DeepSeek's p90 task cost of `$0.43`).

### 5.2 Exact Non-Completed Breakdown per Arm

| Arm | Completed | Failed (`error`) | Missing Outcome (`error`) | Wall Timeout | Hard Budget Cap | Exact Non-Completed Task IDs & Causes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Kimi K3.1 Pro** (`10` non-completed) | 72 | 5 | 1 | 2 | 2 | `failed` (5): 1 upstream OpenRouter HTTP 429 (`019`) + 4 `No progress` repeated tool-arg loop aborts (`047`, `053`, `060`, `070`); `missing_outcome` (1): `048`; `wall_timeout` at 5,400 s (2): `056`, `108`; `$10` `budget_cap` (2): `067`, `079`. |
| **DeepSeek-V4.1-Flash-1017** (`19` non-completed) | 63 | 6 | 1 | 12 | 0 | `wall_timeout` at 3,600 s (12): `030, 042, 054, 056, 057, 058, 064, 090, 094, 103, 106, 108` (`030` still passed `1.0`); `failed` (6): `019, 047, 060, 063, 101, 102` (`063` still passed `1.0`); `missing_outcome` (1): `048`. |
| **MuseSpark 1.3 ($6 cap)** (`17` non-completed) | 65 | 0 | 0 | 6 | 11 | `$6` `budget_cap` (11): `042, 047, 048, 050, 052, 065, 067, 081, 084, 094, 108` (`084` scored exact `partial=0.99999 < 1.0`, strict `binary=0`, and recorded `status="budget_cap"` at `$5.0194`; see Section 7 appendix notes); `wall_timeout` at 3,600 s (6): `012, 046, 064, 079, 090, 106` (`046` passed `1.0`). |

### 5.3 Near-Miss Analysis (`partial >= 0.85`, `binary = 0`) & Next Generalizable Harness Improvements

Across all three arms, strict exact-`1.0` scoring leaves substantial near-miss mass just below binary completion: **12 tasks** on `Kimi K3.1 Pro`, **12 tasks** on `DeepSeek-V4.1-Flash-1017`, and **9 tasks** on `MuseSpark 1.3 ($6 cap)` scored `>= 0.85` partial without reaching exact `1.0`. All 12 near-misses on `Kimi K3.1 Pro` terminated cleanly (`status=completed`):

| Task | Kimi Partial Score | Status | Cost (USD) | Wall (s) | Requests |
| --- | ---: | --- | ---: | ---: | ---: |
| `task_024` | **0.9948** | `completed` | $2.32 | 1363.5 | 113 |
| `task_105` | **0.9860** | `completed` | $1.99 | 1535.7 | 97 |
| `task_080` | **0.9846** | `completed` | $2.13 | 1168.4 | 99 |
| `task_008` | **0.9725** | `completed` | $6.71 | 3197.1 | 285 |
| `task_091` | **0.9635** | `completed` | $5.04 | 2220.9 | 191 |
| `task_084` | **0.9600** | `completed` | $4.63 | 1868.0 | 127 |
| `task_040` | **0.9500** | `completed` | $0.79 | 1104.7 | 62 |
| `task_087` | **0.9100** | `completed` | $4.44 | 1207.3 | 207 |
| `task_081` | **0.9000** | `completed` | $7.92 | 2589.9 | 339 |
| `task_034` | **0.8750** | `completed` | $1.58 | 1773.5 | 139 |
| `task_043` | **0.8750** | `completed` | $1.93 | 1482.2 | 102 |
| `task_025` | **0.8519** | `completed` | $2.29 | 1277.5 | 127 |

**Concrete next generalizable harness improvements implied by the failure taxonomy:**

1. **Transient provider 429 retry/backoff with jitter:** Recovers upstream rate-limit aborts like Kimi `task_019` (`$0.11`, 0.00 partial) without wasting an episode.
2. **Progressive recovery before `No progress` hard abort:** Four Kimi tasks (`047`, `053`, `060`, `070`) aborted on repeated tool arguments; injecting a structured reflection/re-plan nudge before terminating can break stuck tool loops in everyday CLI and desktop sessions alike.
3. **Last-mile checklist verification on near-complete outputs:** Six Kimi tasks landed between `0.960` and `0.995` partial (`024=0.9948`, `105=0.9860`, `080=0.9846`, `008=0.9725`, `091=0.9635`, `084=0.9600`). Sharpening the completion verifier's structured check against explicit user constraints (file paths, formatting, exact counts) directly converts near-misses into exact completions.
4. **Graceful outcome sealing on wall/budget boundaries:** Ensures `task_048`-class `missing_outcome` errors always flush partial telemetry and final state cleanly.

## 6. Reproducibility & Provenance Pins

### 6.1 Benchmark & Environment Pins

| Pin | Exact Value |
| --- | --- |
| Benchmark & Release | `OSWorld 2.1` (`osworld-v2.1`) |
| Dataset Split | `offline (test_v2_offline_no_internet.json)` (82 tasks, zero excluded) |
| Offline Manifest SHA-256 | `a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257` |
| Guest Image (AMI) | `ami-01017272139e01feb` (`us-east-1`, 1920×1080) |
| Guest Instance Class | `m5.2xlarge` |
| Primary Sealed Artifact | [`results_v21_offline82_2026_12.json`](results_v21_offline82_2026_12.json) (schema `1.0`, generated `2026-12-04`) |
| Official Leaderboard Snapshot | `https://osworld-v2.xlang.ai/static/data/leaderboard/official-results.json?v=leaderboard-minimax-m31-flash-v11` (`updatedAt: 2026-12-01`, 57 rows) |

### 6.2 Per-Arm Software & Runner Configuration

| Parameter | `kimi-k3.1-pro` | `deepseek-v4.1-flash-1017` | `musespark-1.3-cap6` |
| --- | --- | --- | --- |
| Model ID | `moonshotai/kimi-k3.1-pro` | `deepseek/deepseek-v4.1-flash-1017` | `meta-llama/musespark-1.3` |
| Provider Route | `openrouter` | `deepseek-direct (with openrouter fallback on replay)` | `openrouter` |
| `local-operator` Release / Commit | `v0.117.13` (`dd5b339ccfad`) | `v0.117.10` (`2c029a21cc96`) | `v0.117.10` (`2c029a21cc96`) |
| Feature Commit(s) | `651af14a0fdc` | `6ace199282a0`, `b5afa553158e`, `11311a3ac4bc` | `6ace199282a0`, `b5afa553158e`, `11311a3ac4bc` |
| Reasoning Effort | `max` | `max` | `max` |
| `compaction_threshold_tokens` | `140000` | `null` (default) | `null` (default) |
| Verifier Rounds / Wall Budget | `2` rounds / `300 s` | `2` rounds / `180 s` | `2` rounds / `180 s` |
| Episode Wall Cap (`wall_s_cap`) | `5400 s` | `3600 s` | `3600 s` |
| Hard Spend Cap (`max_usd_cap`) | `$10.00` | `$10.00` | `$6.00` |
| Recorded Wave(s) | `full82-kimi31-v1`, `gitlab-026-kimi31` | `full82-ds1017-v1`, `clock-fix-002-v2`, `replay-ds1017-infra`, `replay-ds1017-094`, `replay-ds1017-047-048-v2`, `gitlab-026-ds1017` | `pilot10-muse13-v1`, `full82-muse13-v1`, `replay-muse13-infra`, `replay-muse13-056`, `gitlab-026-muse13` |

## 7. Per-Task Results Appendix (All 82 Tasks)

<details>
<summary>All 82 scored offline tasks (<code>task_001</code>–<code>task_108</code>) across Kimi K3.1 Pro, DeepSeek-V4.1-Flash-1017, and MuseSpark 1.3 ($6 cap)</summary>

| Task | Kimi Bin | Kimi Partial | Kimi Cost | Kimi Status | DeepSeek Bin | DeepSeek Partial | DeepSeek Cost | DeepSeek Status | MuseSpark Bin | MuseSpark Partial | MuseSpark Cost | MuseSpark Status |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `task_001` | 1 | 1.0000 | $0.5011 | `completed` | 1 | 1.0000 | $0.2065 | `completed` | 1 | 1.0000 | $0.4781 | `completed` |
| `task_002` | 1 | 1.0000 | $1.5951 | `completed` | 1 | 1.0000 | $0.0912 | `completed` | 1 | 1.0000 | $1.4793 | `completed` |
| `task_003` | 0 | 0.0000 | $0.7834 | `completed` | 0 | 0.0000 | $0.3274 | `completed` | 0 | 0.0000 | $0.7820 | `completed` |
| `task_004` | 0 | 0.8000 | $1.8821 | `completed` | 0 | 0.7778 | $0.1994 | `completed` | 0 | 0.7667 | $0.8277 | `completed` |
| `task_005` | 1 | 1.0000 | $7.0191 | `completed` | 0 | 0.4000 | $0.0859 | `completed` | 1 | 1.0000 | $1.9829 | `completed` |
| `task_007` | 0 | 0.8000 | $1.8209 | `completed` | 0 | 0.8000 | $0.4331 | `completed` | 0 | 0.8000 | $2.1817 | `completed` |
| `task_008` | 0 | 0.9725 | $6.7083 | `completed` | 1 | 1.0000 | $0.3469 | `completed` | 0 | 0.0500 | $2.8545 | `completed` |
| `task_010` | 1 | 1.0000 | $0.6856 | `completed` | 1 | 1.0000 | $0.2169 | `completed` | 1 | 1.0000 | $0.7338 | `completed` |
| `task_012` | 1 | 1.0000 | $0.5987 | `completed` | 1 | 1.0000 | $0.0737 | `completed` | 0 | 0.6000 | $3.7690 | `wall_timeout` |
| `task_013` | 1 | 1.0000 | $1.2518 | `completed` | 1 | 1.0000 | $0.0359 | `completed` | 1 | 1.0000 | $0.6412 | `completed` |
| `task_015` | 1 | 1.0000 | $0.7677 | `completed` | 0 | 0.4400 | $0.1808 | `completed` | 0 | 0.9933 | $2.0991 | `completed` |
| `task_018` | 0 | 0.0000 | $2.2914 | `completed` | 1 | 1.0000 | $0.3078 | `completed` | 1 | 1.0000 | $2.2811 | `completed` |
| `task_019` | 0 | 0.0000 | $0.1145 | `failed` | 0 | 0.0000 | $0.0277 | `failed` | 0 | 0.4400 | $3.6175 | `completed` |
| `task_020` | 0 | 0.1000 | $3.3193 | `completed` | 0 | 0.1000 | $0.2187 | `completed` | 0 | 0.1000 | $3.6109 | `completed` |
| `task_021` | 0 | 0.3000 | $3.0336 | `completed` | 0 | 0.3333 | $0.1935 | `completed` | 0 | 0.3333 | $2.4801 | `completed` |
| `task_022` | 1 | 1.0000 | $2.0455 | `completed` | 1 | 1.0000 | $0.1195 | `completed` | 1 | 1.0000 | $0.7246 | `completed` |
| `task_024` | 0 | 0.9948 | $2.3154 | `completed` | 0 | 0.2448 | $0.1564 | `completed` | 0 | 0.0000 | $5.4687 | `completed` |
| `task_025` | 0 | 0.8519 | $2.2944 | `completed` | 0 | 0.9293 | $0.2324 | `completed` | 0 | 0.8148 | $2.7858 | `completed` |
| `task_026` | 0 | 0.4894 | $3.0714 | `completed` | 0 | 0.5000 | $0.1657 | `completed` | 0 | 0.5000 | $2.9043 | `completed` |
| `task_028` | 1 | 1.0000 | $0.9733 | `completed` | 1 | 1.0000 | $0.1286 | `completed` | 1 | 1.0000 | $1.7415 | `completed` |
| `task_029` | 1 | 1.0000 | $4.0334 | `completed` | 1 | 1.0000 | $0.1641 | `completed` | 0 | 0.9697 | $2.8422 | `completed` |
| `task_030` | 1 | 1.0000 | $0.7451 | `completed` | 1 | 1.0000 | $0.0495 | `wall_timeout` | 1 | 1.0000 | $1.0605 | `completed` |
| `task_031` | 0 | 0.7143 | $4.3618 | `completed` | 0 | 0.7143 | $0.1098 | `completed` | 0 | 0.7143 | $3.3051 | `completed` |
| `task_034` | 0 | 0.8750 | $1.5836 | `completed` | 0 | 0.7188 | $0.1078 | `completed` | 0 | 0.8438 | $3.3345 | `completed` |
| `task_035` | 0 | 0.0000 | $0.8715 | `completed` | 0 | 0.0000 | $0.2349 | `completed` | 0 | 0.5000 | $1.4302 | `completed` |
| `task_038` | 1 | 1.0000 | $1.9716 | `completed` | 1 | 1.0000 | $0.0947 | `completed` | 1 | 1.0000 | $1.8905 | `completed` |
| `task_040` | 0 | 0.9500 | $0.7939 | `completed` | 0 | 0.7000 | $0.0996 | `completed` | 0 | 0.7000 | $1.2578 | `completed` |
| `task_042` | 0 | 0.6000 | $4.2445 | `completed` | 0 | 0.2800 | $0.1315 | `wall_timeout` | 0 | 0.8100 | $6.0269 | `budget_cap` |
| `task_043` | 0 | 0.8750 | $1.9294 | `completed` | 0 | 0.8750 | $0.2350 | `completed` | 1 | 1.0000 | $1.1052 | `completed` |
| `task_044` | 0 | 0.6000 | $1.2701 | `completed` | 0 | 0.6000 | $0.1968 | `completed` | 1 | 1.0000 | $1.6113 | `completed` |
| `task_045` | 1 | 1.0000 | $0.6192 | `completed` | 1 | 1.0000 | $0.1965 | `completed` | 0 | 0.9500 | $0.6423 | `completed` |
| `task_046` | 1 | 1.0000 | $1.5401 | `completed` | 1 | 1.0000 | $0.0767 | `completed` | 1 | 1.0000 | $4.6709 | `wall_timeout` |
| `task_047` | 0 | 0.0000 | $0.0424 | `failed` | 0 | 0.2000 | $0.2613 | `failed` | 0 | 0.0670 | $6.0056 | `budget_cap` |
| `task_048` | 0 | 0.0833 | $0.0000 | `error` | 0 | 0.0833 | $0.0000 | `error` | 0 | 0.0833 | $6.0088 | `budget_cap` |
| `task_049` | 0 | 0.6000 | $2.4263 | `completed` | 0 | 0.2000 | $0.1715 | `completed` | 0 | 0.0000 | $2.9545 | `completed` |
| `task_050` | 0 | 0.5600 | $8.6922 | `completed` | 0 | 0.4700 | $0.3331 | `completed` | 0 | 0.0000 | $6.0165 | `budget_cap` |
| `task_051` | 0 | 0.8000 | $1.6855 | `completed` | 0 | 0.8000 | $0.0893 | `completed` | 1 | 1.0000 | $1.5770 | `completed` |
| `task_052` | 1 | 1.0000 | $0.4252 | `completed` | 1 | 1.0000 | $0.0600 | `completed` | 0 | 0.0000 | $6.0132 | `budget_cap` |
| `task_053` | 0 | 0.0000 | $4.6425 | `failed` | 0 | 0.9913 | $0.7793 | `completed` | 0 | 0.7561 | $3.2022 | `completed` |
| `task_054` | 1 | 1.0000 | $1.2271 | `completed` | 0 | 0.9702 | $0.1819 | `wall_timeout` | 0 | 0.9778 | $1.3486 | `completed` |
| `task_056` | 0 | 0.0000 | $6.4455 | `wall_timeout` | 0 | 0.0000 | $0.1544 | `wall_timeout` | 0 | 0.0000 | $4.3461 | `completed` |
| `task_057` | 0 | 0.6841 | $3.2006 | `completed` | 0 | 0.5738 | $0.6681 | `wall_timeout` | 0 | 0.6043 | $5.9906 | `completed` |
| `task_058` | 0 | 0.0000 | $6.3480 | `completed` | 0 | 0.1000 | $0.2891 | `wall_timeout` | 0 | 0.0000 | $3.8013 | `completed` |
| `task_059` | 0 | 0.2000 | $1.8406 | `completed` | 0 | 0.2000 | $0.3920 | `completed` | 1 | 1.0000 | $1.7784 | `completed` |
| `task_060` | 0 | 0.1000 | $4.3220 | `failed` | 0 | 0.1000 | $0.0629 | `failed` | 0 | 0.1000 | $3.3677 | `completed` |
| `task_061` | 1 | 1.0000 | $0.2605 | `completed` | 1 | 1.0000 | $0.0738 | `completed` | 1 | 1.0000 | $0.3194 | `completed` |
| `task_063` | 1 | 1.0000 | $0.8401 | `completed` | 1 | 1.0000 | $0.0986 | `failed` | 0 | 0.6000 | $3.9957 | `completed` |
| `task_064` | 1 | 1.0000 | $2.1854 | `completed` | 0 | 0.0000 | $0.1450 | `wall_timeout` | 0 | 0.0000 | $1.2829 | `wall_timeout` |
| `task_065` | 1 | 1.0000 | $5.8639 | `completed` | 0 | 0.0000 | $0.2992 | `completed` | 0 | 0.0000 | $6.0175 | `budget_cap` |
| `task_066` | 1 | 1.0000 | $1.1540 | `completed` | 1 | 1.0000 | $0.2520 | `completed` | 1 | 1.0000 | $1.0324 | `completed` |
| `task_067` | 0 | 0.0000 | $10.1025 | `budget_cap` | 0 | 0.4844 | $0.4730 | `completed` | 0 | 0.0000 | $6.0984 | `budget_cap` |
| `task_068` | 1 | 1.0000 | $0.4197 | `completed` | 1 | 1.0000 | $0.2126 | `completed` | 1 | 1.0000 | $1.1127 | `completed` |
| `task_069` | 1 | 1.0000 | $2.9448 | `completed` | 0 | 0.7500 | $0.2244 | `completed` | 1 | 1.0000 | $3.8068 | `completed` |
| `task_070` | 0 | 0.0000 | $0.4118 | `failed` | 0 | 0.8500 | $0.0737 | `completed` | 0 | 0.8500 | $4.7951 | `completed` |
| `task_072` | 0 | 0.7250 | $1.7150 | `completed` | 0 | 0.7250 | $0.1541 | `completed` | 0 | 0.7200 | $2.7730 | `completed` |
| `task_073` | 1 | 1.0000 | $1.1705 | `completed` | 1 | 1.0000 | $0.2187 | `completed` | 1 | 1.0000 | $5.4440 | `completed` |
| `task_076` | 1 | 1.0000 | $0.9168 | `completed` | 1 | 1.0000 | $0.1184 | `completed` | 1 | 1.0000 | $0.5954 | `completed` |
| `task_077` | 0 | 0.8299 | $5.0395 | `completed` | 0 | 0.8996 | $0.3908 | `completed` | 0 | 0.5760 | $2.3148 | `completed` |
| `task_079` | 0 | 0.0000 | $10.0052 | `budget_cap` | 0 | 0.0000 | $0.4445 | `completed` | 0 | 0.5550 | $4.6869 | `wall_timeout` |
| `task_080` | 0 | 0.9846 | $2.1269 | `completed` | 0 | 0.9615 | $0.1816 | `completed` | 0 | 0.9313 | $3.7218 | `completed` |
| `task_081` | 0 | 0.9000 | $7.9155 | `completed` | 0 | 0.9000 | $0.2628 | `completed` | 0 | 0.0000 | $6.0114 | `budget_cap` |
| `task_082` | 1 | 1.0000 | $1.8049 | `completed` | 1 | 1.0000 | $0.2551 | `completed` | 1 | 1.0000 | $3.6651 | `completed` |
| `task_084` | 0 | 0.9600 | $4.6290 | `completed` | 0 | 1.0000 | $0.1434 | `completed` | 0 | 1.0000 | $5.0194 | `budget_cap` |
| `task_085` | 0 | 0.6470 | $0.6524 | `completed` | 0 | 0.6611 | $0.1957 | `completed` | 0 | 0.5714 | $2.2325 | `completed` |
| `task_087` | 0 | 0.9100 | $4.4364 | `completed` | 0 | 0.4900 | $0.5122 | `completed` | 0 | 0.5900 | $4.5951 | `completed` |
| `task_088` | 1 | 1.0000 | $3.4624 | `completed` | 1 | 1.0000 | $0.4577 | `completed` | 1 | 1.0000 | $2.2394 | `completed` |
| `task_089` | 0 | 0.8000 | $1.7733 | `completed` | 0 | 0.9500 | $0.1848 | `completed` | 0 | 0.8000 | $0.4848 | `completed` |
| `task_090` | 0 | 0.8250 | $9.7706 | `completed` | 0 | 0.6017 | $0.1743 | `wall_timeout` | 0 | 0.0175 | $4.1017 | `wall_timeout` |
| `task_091` | 0 | 0.9635 | $5.0437 | `completed` | 0 | 0.9700 | $0.5016 | `completed` | 0 | 0.9875 | $3.5179 | `completed` |
| `task_092` | 1 | 1.0000 | $1.6487 | `completed` | 1 | 1.0000 | $0.2388 | `completed` | 1 | 1.0000 | $1.5052 | `completed` |
| `task_093` | 0 | 0.0000 | $5.2580 | `completed` | 0 | 0.0000 | $0.2279 | `completed` | 0 | 0.0000 | $2.4966 | `completed` |
| `task_094` | 1 | 1.0000 | $5.1591 | `completed` | 0 | 0.0000 | $0.1946 | `wall_timeout` | 0 | 0.0000 | $6.0339 | `budget_cap` |
| `task_098` | 0 | 0.0000 | $2.6512 | `completed` | 0 | 0.6667 | $0.1206 | `completed` | 0 | 0.0000 | $1.8758 | `completed` |
| `task_100` | 1 | 1.0000 | $0.8305 | `completed` | 1 | 1.0000 | $0.4511 | `completed` | 1 | 1.0000 | $1.0925 | `completed` |
| `task_101` | 0 | 0.2500 | $2.0271 | `completed` | 0 | 0.0000 | $0.0789 | `failed` | 0 | 0.0000 | $2.9966 | `completed` |
| `task_102` | 0 | 0.1000 | $1.8800 | `completed` | 0 | 0.1000 | $0.1346 | `failed` | 0 | 0.3000 | $1.7913 | `completed` |
| `task_103` | 0 | 0.7033 | $4.0067 | `completed` | 0 | 0.6453 | $0.2846 | `wall_timeout` | 0 | 0.5679 | $4.5741 | `completed` |
| `task_104` | 0 | 0.8341 | $3.3877 | `completed` | 0 | 0.9100 | $0.2896 | `completed` | 0 | 0.8144 | $0.8915 | `completed` |
| `task_105` | 0 | 0.9860 | $1.9886 | `completed` | 1 | 1.0000 | $0.2155 | `completed` | 0 | 0.9300 | $1.3847 | `completed` |
| `task_106` | 0 | 0.5450 | $2.3934 | `completed` | 0 | 0.3410 | $0.1822 | `wall_timeout` | 0 | 0.0000 | $2.0458 | `wall_timeout` |
| `task_107` | 1 | 1.0000 | $3.6062 | `completed` | 0 | 0.6250 | $0.8461 | `completed` | 1 | 1.0000 | $5.7530 | `completed` |
| `task_108` | 0 | 0.0000 | $6.6202 | `wall_timeout` | 0 | 0.0000 | $0.4176 | `wall_timeout` | 0 | 0.4750 | $6.0085 | `budget_cap` |
| **Summary (82/82)** | **31/82 (37.80%)** | **68.19%** | **$234.44** | 72 ok | **26/82 (31.71%)** | **64.19%** | **$18.62** | 63 ok | **26/82 (31.71%)** | **61.90%** | **$243.35** | 65 ok |

*Appendix notes:* (1) On `task_084`, both `DeepSeek-V4.1-Flash-1017` (`completed`) and `MuseSpark 1.3 ($6 cap)` (`budget_cap`) scored exact `partial = 0.99999` (`< 1.0`, rounding to `1.0000` at 4 decimal places), so both remain strict `binary = 0` under exact `== 1.0` scoring. (2) `MuseSpark 1.3 ($6 cap)` `task_084` exited with `status="budget_cap"` (`terminal_reason="budget-cap"`) at `$5.0194` recorded spend under the arm's nominal `$6.00` spend cap (whereas the other 10 capped MuseSpark tasks recorded `$6.0056–$6.0984`). (3) `task_048` on Kimi (`5,895.0 s`) and DeepSeek (`4,092.9 s`) exited with `status="error"`, `terminal_reason="missing_outcome"`, leaving logged cost at `$0.0000` (see Section 5.1 for upper-bound cost sensitivity).

</details>
