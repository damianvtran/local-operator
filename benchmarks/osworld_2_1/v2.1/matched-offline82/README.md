# OSWorld 2.1 Offline-82 (`K = 2`): Pre-Registered Same-Model Matched Evaluation

**Status: Completed pre-registered `K = 2` O'Brien-Fleming matched confirmation (`656` paid episodes = `328` counterbalanced matched pairs across two independent full 82-task blocks; `34,212` total HTTP requests, `34,198` priced requests, `0` unknown-cost accepted requests, `0` missing wire served models, `$563.71` total agent token wire spend).** Every headline figure, confidence interval, task-cluster p-value, and table below is derived deterministically from the sanitized, immutable [`episodes.jsonl`](episodes.jsonl) archive via credential-free [`replay.py`](replay.py) into [`summary.json`](summary.json). Full pins, pre-registration SHA-256 (`22aeb830...`), Block 2 OBF trigger record (`5b334afd...`), OpenRouter rate cards, protocol deviations, and zero-instance AWS teardown receipt live in [`run_identity.json`](run_identity.json).

Governing specification: [`PROTOCOL.md`](PROTOCOL.md). Historical exploratory 20-task pilot (December 5, 2026): [`../matched-offline20/README.md`](../matched-offline20/README.md). Separate non-matched multi-model baseline: [`../../RESULTS_V21_OFFLINE82_2026_12.md`](../../RESULTS_V21_OFFLINE82_2026_12.md).

---

## 1. Executive Summary & Claim-Gate Verdict

Following the exploratory 20-task pilot ([`matched-offline20`](../matched-offline20/README.md), where `local-operator v0.118.0` was `1.43×` more expensive than Claude Code on Claude Sonnet 5.5 and `2.95×` more expensive than Codex CLI on GPT-6.2 Sol), **11 generalizable harness PRs** were merged to `main` (`#4853`, `#4859`, `#4861`, `#4862`, `#4864`, `#4873`, `#4876`, `#4880`, `#4882`, `#4887`, `#4892` — zero OSWorld task special-casing) and frozen into an immutable wheel (`local-operator==0.118.13`, commit `c238861842d3515589d991f774bb1164cc13242c`, SHA-256 `ecc5a4fe...`).

We then executed the full **82-task `osworld-v2.1` offline split** (`26` online-only tasks out of scope; `62` strictly unexposed held-out tasks never inspected during development or between blocks, plus the `20` previously exposed dev cohort tasks reported separately) across **two independent, interleaved, 41/41 counterbalanced blocks (`K = 2`)** comparing `local-operator 0.118.13` against **Claude Code `2.1.337`** (same `anthropic/claude-sonnet-5.5` model) and **Codex CLI `0.174.0`** (same `openai/gpt-6.2-sol` model) under identical budgets (`wall_s = 3600`, `max_usd = $8.00`, `reasoning_effort = high`), identical pinned `desktop_mcp` server, identical `m5.2xlarge` Ubuntu guest snapshot (`ami-01017272139e01feb`), and OSWorld 2.1's official judge and user-simulator model (**`anthropic/claude-sonnet-4.6`**).

- **Scope classification:** Per [`PROTOCOL.md`](PROTOCOL.md), this is a **secondary native-product comparison** (`tool_surface_mode: "stock"`, retaining each product's native shell/file tooling beside the identical shared `desktop_mcp` binary), **not** an official XLANG leaderboard submission.
- **Zero pseudo-replication:** All pooled `K = 2` CIs and p-values resample or sign-flip **whole task clusters** (`G = 82` for `all-82`, `G = 62` for `unexposed-62`, `G = 20` for `exposed-20`), keeping both replicate pairs of a task together.
- **Sequential stopping:** Under the pre-registered `K = 2` O'Brien-Fleming (OBF) plan (`Block 1` two-sided boundary `α₁ = 0.0052` per test / `0.0026` Bonferroni `×2`; `Block 2` final boundary `α₂ = 0.0480` per test / `0.0240` Bonferroni `×2`), Block 1 did not cross `0.0026` on Claude Sonnet 5.5 cost (`Wilcoxon Bonf = 0.0102`, `Perm Bonf = 0.0611`) or Sol `all-82` pooled ratio (`Perm Bonf = 0.0435`), triggering the single pre-registered final Block 2 on the identical frozen wheel (`c238861842`). Data collection stopped permanently after Block 2.

### Significance star legend (used throughout tables and figures)

- `*` = `p < 0.05` · `**` = `p < 0.01` · `***` = `p < 0.001` · `ns` = `p ≥ 0.05` (two-sided unadjusted unless explicitly marked `Bonf ×2` or `Holm`).
- Final OBF `K = 2` confirmation boundaries: **`α₂ = 0.0480`** (unadjusted) and **`α₂ = 0.0240`** (Bonferroni `×2` across the 2 primary model families).

### Pooled `K = 2` Headline Table (Pre-Registered Splits, Task-Cluster Inference)

| Model Family (`lop 0.118.13` vs. Peer) | Cohort (`pairs / clusters`) | Strict Binary (`exact 1.0`) · Δ (`95% cBoot CI`) | Binary `cPerm p` (`Obuch. p`) | Mean Partial · Δ (`95% cBoot CI`) | Partial `cWilc p` (`cPerm p`) | Total Wire Cost · `R = sum(lop)/sum(peer)` (`95% cFieller CI`) | Cost `cWilc p` (`Bonf ×2`) | Cost `cPerm(log R) p` (`Bonf ×2`) | Cheaper Pairs / Tasks | USD / Solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | **`all-82` ITT** (`164 / 82`) | **68/164 (41.5%)** vs. 57/164 (34.8%) · **+6.71 pp** `[+0.61, +13.41]` | `0.069` `ns` (`0.048 *`) | **73.92%** vs. 69.92% · **+4.00 pp** `[-1.07, +9.55]` | `0.313` `ns` (`0.146` `ns`) | **$156.27** vs. $173.22 · **`0.9022×`** (`-9.8%`) `[0.763, 1.038]` | **`0.0045 **`** (`0.0091 **`) | `0.155` `ns` (`0.310` `ns`) | **99/164 (60.4%)** / 53/82 | **$2.30** vs. $3.04 (`-24.4%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | `all-scored` (`161 / 81`) | **68/161 (42.2%)** vs. 56/161 (34.8%) · **+7.45 pp** `[+1.24, +14.20]` | **`0.039 *`** (`0.028 *`) | **75.30%** vs. 70.21% · **+5.09 pp** `[+0.58, +10.26]` | `0.194` `ns` (**`0.047 *`**) | **$154.77** vs. $171.83 · **`0.9008×`** (`-9.9%`) `[0.760, 1.037]` | **`0.0034 **`** (`0.0068 **`) | `0.153` `ns` (`0.305` `ns`) | **98/161 (60.9%)** / 53/81 | **$2.28** vs. $3.07 (`-25.8%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | **`unexposed-62` ITT** (`124 / 62`) | **58/124 (46.8%)** vs. 51/124 (41.1%) · **+5.65 pp** `[-0.81, +13.71]` | `0.197` `ns` (`0.127` `ns`) | **75.50%** vs. 71.14% · **+4.36 pp** `[-2.12, +11.61]` | `0.469` `ns` (`0.227` `ns`) | **$117.33** vs. $121.50 · **`0.9656×`** (`-3.4%`) `[0.788, 1.134]` | `0.078` `ns` (`0.157` `ns`) | `0.690` `ns` (`1.000` `ns`) | **70/124 (56.5%)** / 38/62 | **$2.02** vs. $2.38 (`-15.1%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | `exposed-20` ITT (`40 / 20`) | **10/40 (25.0%)** vs. 6/40 (15.0%) · **+10.00 pp** `[-2.50, +27.50]` | `0.376` `ns` (`0.206` `ns`) | **69.02%** vs. 66.14% · **+2.89 pp** `[-0.83, +7.89]` | `0.240` `ns` (`0.274` `ns`) | **$38.94** vs. $51.71 · **`0.7531×`** (`-24.7%`) **`[0.541, 0.976]`** | **`0.0094 **`** (`0.0189 *`) | **`0.018 *`** (`0.037 *`) | **29/40 (72.5%)** / 15/20 | **$3.89** vs. $8.62 (`-54.8%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | **`all-82` ITT** (`164 / 82`) | **68/164 (41.5%)** vs. 59/164 (36.0%) · **+5.49 pp** `[+0.00, +11.59]` | `0.094` `ns` (`0.061` `ns`) | **72.84%** vs. 68.81% · **+4.03 pp** `[-0.10, +8.51]` | **`0.013 *`** (`0.067` `ns`) | **$112.75** vs. $121.48 · **`0.9281×`** (`-7.2%`) `[0.775, 1.099]` | **`2.24e-5 ***`** (`4.49e-5 ***`) | `0.401` `ns` (`0.803` `ns`) | **119/164 (72.6%)** / 62/82 | **$1.66** vs. $2.06 (`-19.5%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | `all-scored` (`162 / 81`) | **68/162 (42.0%)** vs. 59/162 (36.4%) · **+5.56 pp** `[+0.00, +11.73]` | `0.093` `ns` (`0.061` `ns`) | **73.74%** vs. 69.66% · **+4.08 pp** `[-0.11, +8.53]` | **`0.013 *`** (`0.069` `ns`) | **$112.00** vs. $120.67 · **`0.9282×`** (`-7.2%`) `[0.774, 1.101]` | **`2.73e-5 ***`** (`5.46e-5 ***`) | `0.408` `ns` (`0.817` `ns`) | **117/162 (72.2%)** / 61/81 | **$1.65** vs. $2.05 (`-19.5%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | **`unexposed-62` ITT** (`124 / 62`) | **53/124 (42.7%)** vs. 44/124 (35.5%) · **+7.26 pp** **`[+1.61, +13.71]`** | **`0.046 *`** (`0.029 *`) | **71.63%** vs. 65.96% · **+5.67 pp** **`[+1.33, +10.55]`** | **`0.0038 **`** (**`0.017 *`**) | **$70.43** vs. $89.90 · **`0.7834×`** (`-21.7%`) **`[0.714, 0.870]`** | **`9.55e-7 ***`** (`1.91e-6 ***`) | **`2.00e-5 ***`** (`4.00e-5 ***`) | **97/124 (78.2%)** / 50/62 | **$1.33** vs. $2.04 (`-35.0%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | `exposed-20` ITT (`40 / 20`) | 15/40 (37.5%) vs. 15/40 (37.5%) · +0.00 pp `[-10.00, +12.50]` | `1.000` `ns` (`1.000` `ns`) | 76.58% vs. 77.63% · −1.05 pp `[-10.61, +8.42]` | `0.977` `ns` (`0.800` `ns`) | $42.32 vs. $31.58 · `1.3401×` (`+34.0%`) `[0.796, 1.993]` | `0.898` `ns` (`1.000` `ns`) | `0.250` `ns` (`0.500` `ns`) | **22/40 (55.0%)** / 12/20 | $2.82 vs. $2.11 (`+34.0%`) |
| **Cross-Model Pooled** *(secondary)* | **`all-82` ITT** (`328 / 82`) | **136/328 (41.5%)** vs. 116/328 (35.4%) · **+6.10 pp** **`[+1.52, +11.28]`** | **`0.022 *`** (`0.018 *`) | **73.38%** vs. 69.36% · **+4.02 pp** **`[+0.73, +7.47]`** | **`0.0095 **`** (**`0.023 *`**) | **$269.02** vs. $294.69 · **`0.9129×`** (`-8.7%`) `[0.805, 1.021]` | **`3.40e-4 ***`** *(single)* | `0.114` `ns` *(single)* | **218/328 (66.5%)** / 60/82 | **$1.98** vs. $2.54 (`-22.1%`) |
| **Cross-Model Pooled** *(secondary)* | **`unexposed-62` ITT** (`248 / 62`) | **111/248 (44.8%)** vs. 95/248 (38.3%) · **+6.45 pp** **`[+1.21, +12.10]`** | **`0.035 *`** (`0.029 *`) | **73.57%** vs. 68.55% · **+5.01 pp** **`[+1.04, +9.35]`** | **`0.017 *`** (**`0.020 *`**) | **$187.76** vs. $211.40 · **`0.8882×`** (`-11.2%`) `[0.773, 1.004]` | **`0.0012 **`** *(single)* | `0.056` `ns` *(single)* | **167/248 (67.3%)** / 45/62 | **$1.69** vs. $2.23 (`-24.0%`) |

### Strict `PROTOCOL.md §5` Claim-Gate Verdict (Honest Accounting)

- **Where statistical significance IS conclusively established (surviving OBF `K = 2` and Bonferroni `×2` `α₂ = 0.0240`):**
  1. **Per-task paired cost reduction on BOTH models (`all-82` ITT, `cWilc`):** Claude Sonnet 5.5 `p = 0.0045` (`**`, Bonf **`0.0091 ** < 0.0240`**, `99/164 = 60.4%` pairs cheaper, `53/82 = 64.6%` tasks cheaper, median pair ratio `0.890×`); GPT-6.2 Sol `p = 2.24e-5` (`***`, Bonf **`4.49e-5 *** << 0.0240`**, `119/164 = 72.6%` pairs cheaper, `62/82 = 75.6%` tasks cheaper, median pair ratio `0.853×`).
  2. **Pooled total cost ratio, partial score, and binary accuracy on strictly held-out `unexposed-62` for GPT-6.2 Sol (`124` pairs, `62` clusters):** Cost `R = 0.7834×` (`-21.7%`, Fieller `[0.714, 0.870]`, `cPerm Bonf = 4.00e-5 ***`, `cWilc Bonf = 1.91e-6 ***`); partial `+5.67 pp` (`cWilc Bonf = 0.0077 ** < 0.0240`, `cPerm = 0.017 *`, Bonf `0.034`); binary `+7.26 pp` (`[+1.61, +13.71]`, `cPerm = 0.046 * < 0.0480` unadj, Obuchowski `0.029 *`; Bonf `0.091 ns`).
  3. **Pooled total cost ratio on `exposed-20` for Claude Sonnet 5.5 (`40` pairs):** `R = 0.7531×` (`-24.7%`, Fieller `[0.541, 0.976]`, `cPerm = 0.018 *`, `cWilc = 0.0094 **`, Bonf `0.0189 * < 0.0240` — reversing the pilot's `1.43×` on the identical 20 tasks).
  4. **Secondary cross-model pooled accuracy & per-task cost (`328` pairs, `82` task clusters):** Binary **`+6.10 pp`** (`136/328` vs. `116/328`, `[+1.52, +11.28]`, `cPerm p = 0.022 *`, Obuchowski `p = 0.018 *`, `cWilc p = 0.014 *`); partial **`+4.02 pp`** (`cPerm p = 0.023 *`, `cWilc p = 0.0095 **`); per-task cost **`cWilc p = 3.40e-4 ***`** (`218/328 = 66.5%` pairs cheaper).
- **Where the strict `PROTOCOL.md §5` per-model `all-82` conjunction gate is NOT simultaneously cleared:**
  - `PROTOCOL.md §5` asks for **each** model individually on `all-82` to show BOTH binary 95% lower bound `> 0` AND pooled-sum ratio `R` 95% upper bound `< 1` simultaneously under Bonferroni `×2`.
  - **Claude Sonnet 5.5 `all-82` ITT:** Binary 95% cBoot CI **IS strictly `> 0`** (`[+0.61, +13.41] pp`, `cWilc p = 0.036 *`, Obuchowski `p = 0.048 *`, `cPerm p = 0.069 ns`; `all-scored`: `+7.45 pp`, `cPerm p = 0.039 *`), and per-task cost `cWilc` clears Bonferroni OBF (`0.0091 **`), **but** the pooled-sum ratio `R = 0.9022×` has 95% Fieller CI `[0.763, 1.038]` (`cPerm p = 0.155 ns`), crossing `1.0` due to 4 high-spend right-tail tasks (§4).
  - **GPT-6.2 Sol `all-82` ITT:** Per-task cost `cWilc` clears Bonferroni OBF (`4.49e-5 ***`), and `unexposed-62` clears **both** cost (`0.7834×`, `[0.714, 0.870]`) and binary CI (`[+1.61, +13.71] pp`) simultaneously (Bonf `cPerm` binary `0.091 ns`), **but** on `all-82` ITT, binary cBoot lower bound sits at `+0.00 pp` (`[+0.00, +11.59]`, `cPerm p = 0.094 ns`) and pooled-sum ratio `R = 0.9281×` has Fieller CI `[0.775, 1.099]` (`cPerm p = 0.401 ns`) because a single Block 2 `exposed-20` episode (`task_021`, `5.2%` upstream prompt-cache hit rate, `+$5.84`) plus `task_048`/`task_029` outweighed the `-$19.47` (`-21.7%`) saving on `unexposed-62`.

---

## 2. Publication Figures (Deterministic Vector SVGs from `replay.py`)

![Figure 1: Strict binary and mean partial accuracy with 95% task-cluster bootstrap CIs and paired-effect forest plots across cohorts.](figures/fig1_binary_and_partial_paired.svg)

![Figure 2: Matched-pair episode wire cost scatter (log-log, N=164 pairs per model) with identity line, pooled ratio, and annotated tail episodes.](figures/fig2_paired_cost_scatter.svg)

![Figure 3: Per-task 2-block mean paired partial-score differences across all 82 tasks and episode termination status across all 656 episodes.](figures/fig3_partial_delta_and_termination.svg)

![Figure 4: Exact OpenRouter billing component breakdown, pooled cost ratio Fieller 95% CI forest plot, wall time, and API request volume.](figures/fig4_cost_composition_and_latency.svg)

![Figure 5: Cost-ratio progression from the Dec 5 exploratory 20-task pilot (v0.118.0) to Dec 6 K=2 confirmation (v0.118.13), plus 4/4 block reproducibility.](figures/fig5_pilot_to_confirm_and_blocks.svg)

---

## 3. Independent Block Reproducibility, Order Balance & Sensitivity Analyses

### 3.1 Per-Block Reproducibility (`4/4` Full-82 Blocks Ahead on Strict Binary)

| Family | Block (`n = 82`, `41/41` order) | Binary `lop` vs. `peer` (`Δ pp`, exact McNemar `p`) | Discordant (`both / lop / peer / neither`) | Mean Partial `lop` vs. `peer` (`Δ pp`, `cWilc p`) | Wire Cost `lop` vs. `peer` (`R`, 95% Fieller CI) | Cost `cWilc p` (`cPerm p`) | Cheaper Tasks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** | Block 1 (`confirm82`) | **33/82 (40.2%)** vs. 28/82 (34.1%) (`+6.10 pp`, `p = 0.267 ns`) | `24 / 9 / 4 / 45` | **73.28%** vs. 68.85% (`+4.44 pp`, `0.603 ns`) | **$74.58** vs. $88.61 (**`0.8416×`**, `[0.706, 0.988]`) | **`0.0051 **`** (**`0.031 *`**) | **51/82 (62.2%)** |
| **Claude Sonnet 5.5** | Block 2 (`confirm82b2`) | **35/82 (42.7%)** vs. 29/82 (35.4%) (`+7.32 pp`, `p = 0.180 ns`) | `25 / 10 / 4 / 43` | **74.56%** vs. 71.00% (`+3.56 pp`, `0.234 ns`) | **$81.69** vs. $84.61 (**`0.9656×`**, `[0.786, 1.139]`) | `0.054 ns` (`0.698 ns`) | **48/82 (58.5%)** |
| **GPT-6.2 Sol** | Block 1 (`confirm82`) | **33/82 (40.2%)** vs. 31/82 (37.8%) (`+2.44 pp`, `p = 0.727 ns`) | `28 / 5 / 3 / 46` | 71.14% vs. 71.21% (`−0.07 pp`, `0.376 ns`) | **$51.64** vs. $60.54 (**`0.8530×`**, `[0.738, 0.981]`) | **`3.31e-6 ***`** (**`0.022 *`**) | **65/82 (79.3%)** |
| **GPT-6.2 Sol** | Block 2 (`confirm82b2`) | **35/82 (42.7%)** vs. 28/82 (34.1%) (**`+8.54 pp`, `p = 0.039 *`**) | `27 / 8 / 1 / 46` | **74.53%** vs. 66.40% (**`+8.13 pp`, `1.19e-4 ***`**) | $61.10 vs. $60.93 (`1.0028×`, `[0.767, 1.266]`) | **`0.0076 **`** (`0.986 ns`) | **54/82 (65.9%)** |

On **strictly held-out `unexposed-62`** alone for GPT-6.2 Sol, both blocks replicated the `~21–22%` cost reduction independently:
- Block 1 (`n = 62`): `$34.88` vs. `$45.01` (**`R = 0.7750×`**, Fieller `[0.706, 0.857]`, `cPerm p = 2.00e-5 ***`, `cWilc p = 9.21e-7 ***`, **`52/62 = 83.9%`** cheaper), binary `26/62` vs. `23/62` (`+4.84 pp`).
- Block 2 (`n = 62`): `$35.55` vs. `$44.89` (**`R = 0.7919×`**, Fieller `[0.701, 0.909]`, `cPerm p = 5.20e-4 ***`, `cWilc p = 3.40e-4 ***`, **`45/62 = 72.6%`** cheaper), binary `27/62` vs. `21/62` (`+9.68 pp`), partial `72.71%` vs. `63.97%` (`+8.74 pp`, `cWilc p = 1.40e-4 ***`).

### 3.2 Strict-Parity, All-Scored & Manski Best/Worst Bounds (8 Evaluator Exceptions)

| Split / Sensitivity (`K = 2`) | `n_pairs` | Binary Δ (`95% cBoot`) | Partial Δ (`95% cBoot`) | Cost `R` (`95% cFieller`) | Cost `cWilc p` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Sonnet 5.5 · `all-82` ITT** (`eval-err = 0`) | `164` | `+6.71 pp` `[+0.61, +13.41]` | `+4.00 pp` `[-1.07, +9.55]` | `0.9022×` `[0.763, 1.038]` | `0.0045 **` |
| **Sonnet 5.5 · Manski worst / best bounds** (`3 lop`, `1 cc` unscored) | `164` | **`[+6.10, +8.54] pp`** | **`[+3.39, +5.83] pp`** | *(all real wire USD)* | — |
| **Sonnet 5.5 · `all-scored` / `strict-parity`** *(identical)* | `161` | `+7.45 pp` `[+1.24, +14.20]` (`cPerm 0.039 *`) | `+5.09 pp` `[+0.58, +10.26]` (`cPerm 0.047 *`) | `0.9008×` `[0.760, 1.037]` | `0.0034 **` |
| **GPT-6.2 Sol · `all-82` ITT** (`eval-err = 0`) | `164` | `+5.49 pp` `[+0.00, +11.59]` | `+4.03 pp` `[-0.10, +8.51]` | `0.9281×` `[0.775, 1.099]` | `2.24e-5 ***` |
| **GPT-6.2 Sol · Manski worst / best bounds** (`2 lop`, `2 codex` unscored) | `164` | **`[+4.27, +6.71] pp`** | **`[+2.81, +5.25] pp`** | *(all real wire USD)* | — |
| **GPT-6.2 Sol · `all-scored`** *(incl. unbilled SSE reject pairs)* | `162` | `+5.56 pp` `[+0.00, +11.73]` | `+4.08 pp` `[-0.11, +8.53]` | `0.9282×` `[0.774, 1.101]` | `2.73e-5 ***` |
| **GPT-6.2 Sol · `strict-parity`** *(excl. `t040` + `t081` B1 + `t079` B2)* | `160` | `+5.00 pp` `[+0.00, +10.62]` | `+3.63 pp` `[-0.45, +7.88]` | `0.9370×` `[0.778, 1.111]` | `2.73e-5 ***` |
| **GPT-6.2 Sol · `unexposed-62` `strict-parity`** | `120` | `+6.67 pp` `[+0.83, +12.71]` | `+5.20 pp` `[+0.97, +9.80]` | **`0.7872×` `[0.716, 0.872]`** | `1.24e-6 ***` |

Notice **even under adversarial Manski worst-case bounds** (assuming every unscored `lop` episode scored `0.0` and every unscored peer episode scored `1.0`), `local-operator` stays strictly ahead on both binary (`+6.10 pp` Sonnet, `+4.27 pp` Sol) and partial (`+3.39 pp` Sonnet, `+2.81 pp` Sol)!

### 3.3 Counterbalanced Execution Order Check (`164` `lop`-first vs. `164` `peer`-first)

- **Sonnet 5.5:** `lop`-first (`n = 82`): binary **37 vs. 30** (`+8.54 pp`), partial **78.25% vs. 74.50%**, cost **$74.30 vs. $90.18 (`0.8238×`)**; `peer`-first (`n = 82`): binary **31 vs. 27** (`+4.88 pp`), partial **69.59% vs. 65.35%**, cost **$81.98 vs. $83.03 (`0.9873×`)**.
- **GPT-6.2 Sol:** `lop`-first (`n = 82`, includes `t021` B2 `+$5.84`): binary **34 vs. 32** (`+2.44 pp`), partial **71.16% vs. 69.95%**, cost `$58.74` vs. `$57.90` (`1.0145×`); `peer`-first (`n = 82`): binary **34 vs. 27** (`+8.54 pp`), partial **74.52% vs. 67.67%**, cost **$54.00 vs. $63.57 (`0.8495×`)**.

### 3.4 Holm-Bonferroni & Bonferroni `×2` Adjusted p-Values (`pooled_all82_itt` / `pooled_unexposed62_itt`)

| Endpoint | Sonnet `all-82` Raw / Bonf / Holm | Sol `all-82` Raw / Bonf / Holm | Sonnet `unexp-62` Raw / Bonf / Holm | Sol `unexp-62` Raw / Bonf / Holm |
| :--- | ---: | ---: | ---: | ---: |
| Binary `cPerm` | `0.0694` / `0.1388` / `0.1388` | `0.0939` / `0.1877` / `0.1388` | `0.1967` / `0.3934` / `0.1967` | **`0.0456`** / `0.0913` / `0.0913` |
| Binary `Obuchowski` | **`0.0482`** / `0.0964` / `0.0964` | `0.0606` / `0.1211` / `0.0964` | `0.1266` / `0.2533` / `0.1266` | **`0.0290`** / `0.0581` / `0.0581` |
| Partial `cPerm` | `0.1464` / `0.2927` / `0.1464` | `0.0671` / `0.1342` / `0.1342` | `0.2273` / `0.4545` / `0.2273` | **`0.0171`** / `0.0342` / `0.0342` |
| Partial `cWilc` | `0.3127` / `0.6254` / `0.3127` | **`0.0128`** / `0.0257` / `0.0257` | `0.4692` / `0.9385` / `0.4692` | **`0.0038`** / **`0.0077`** / **`0.0077`** |
| Cost `cPerm(log R)` | `0.1550` / `0.3100` / `0.3100` | `0.4015` / `0.8029` / `0.4015` | `0.6900` / `1.0000` / `0.6900` | **`2.00e-5`** / **`4.00e-5`** / **`4.00e-5`** |
| Cost `cWilc` | **`0.0045`** / **`0.0091`** / **`0.0045`** | **`2.24e-5`** / **`4.49e-5`** / **`4.49e-5`** | `0.0784` / `0.1569` / `0.0784` | **`9.55e-7`** / **`1.91e-6`** / **`1.91e-6`** |

---

## 4. Exact Wire Billing Composition, Prefix Caching & Right-Tail Forensics

All **`34,198 / 34,198`** priced API requests reconcile to OpenRouter's `provider_reported_usd` with **zero residuals above `$1e-15`** at `$2.00` fresh input, `$0.10` cache read, `$2.50` 5m cache write, `$4.00` 1h cache write, and `$10.00` output per 1M tokens (zero rate-card fallback requests).

| Arm (`164` episodes each) | Total Wire USD | Fresh Input | Cache Read (`%` share) | Cache Write 5m | Cache Write 1h | Output + Thinking | Accepted Reqs (`ok`) | HTTP 400s | True Prefix Wipes (USD) | Active Wall Hours |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sonnet 5.5 · `lop 0.118.13`** | **$156.27** | $0.14 | **$61.66** (`97.37%`) | **$39.58** | $3.09 | $51.81 | **8,588** | **0** | `20` ($4.44) | **37.37 h** |
| **Sonnet 5.5 · Claude Code `2.1.337`** | $173.22 | $0.05 | $77.17 (`97.74%`) | $44.50 | $0.00 | $51.50 | 8,787 | 6 | `9` ($1.57) | 37.78 h |
| **GPT-6.2 Sol · `lop 0.118.13`** | **$112.75** | $0.84 | **$44.77** (`96.44%`) | $40.28 | $0.00 | $26.86 | **8,242** | **0** | `56` ($6.74)* | 30.31 h |
| **GPT-6.2 Sol · Codex CLI `0.174.0`** | $121.48 | $0.36 | $56.51 (`97.30%`) | $38.83 | $0.00 | $25.78 | 8,580 | 5 | `0` ($0.00) | **27.19 h** |

- **\*Why `sol62` `lop` shows 56 prefix wipes (`$6.74`):** Across **all 124 `unexposed-62` episodes**, `sol62` `lop` had only **3 wipes (`$0.19`)**, and across **all 82 Block 1 episodes** only **3 wipes (`$0.15`)**. Nearly all remaining wipes occurred on a single Block 2 `exposed-20` episode — **`task_021`** — where upstream OpenRouter returned `cached_input_tokens = 0` on turn after turn (`5.2%` cache-read share: `135,557` cached vs. `2,492,316` `cw5m` tokens across 60 turns, **`$6.4682`** total vs. `$0.533` in Block 1; `lop` passed `1.0` vs. Codex `0.0` at `$0.627`).
  - *Diagnostic sensitivity (non-primary — `t021` B2 stays in every primary table):* excluding only `t021` B2 (`n = 163` pairs) moves `sol62` `all-82` pooled ratio from `0.9281×` to **`0.8794×`** (Fieller `[0.759, 1.014]`, `cPerm p = 0.073`, `cWilc p = 4.42e-6 ***`).
- **Right-tail `lop > peer` episodes largely bought higher accuracy:**
  - Sonnet `task_047` (`unexposed-62`): B1 `$2.86` (`1.0`) vs. CC `$0.39` (`0.0`); B2 `$3.49` (`1.0`) vs. CC `$0.72` (`0.0`) — **`+$5.25` for `2/2` vs. `0/2` full passes**.
  - Sonnet `task_079` B2 (`unexposed-62`, the **lone `$8.00` cap hit** across all 656 episodes): `$8.18` (`0.945`, triggered `0.54M` `cw1h` tokens = `$2.15`) vs. CC `$4.88` (`0.800`).
  - Sol `task_048` (`exposed-20`): B1 `$3.28` (`0.500`) vs. Codex `$0.95` (`0.167`); B2 `$3.41` (`0.583`) vs. Codex `$0.67` (`0.167`).
  - Sol `task_029` (`exposed-20`): B1 `$1.93` (`0.939`) vs. Codex `$0.50` (`0.879`); B2 `$2.38` (`0.970`) vs. Codex `$0.71` (`0.970`).
- **Why OSWorld savings (`~8–22%`) differ from `automation_pipeline` (`0.4864×`, `-51.4%`):** `automation_pipeline` runs short text/tool turns where static startup prefix overhead dominates (`0.4864×` verified unchanged via `--reverify` on this exact `c238861842` commit). OSWorld 2.1 runs `~51` visual turns per episode with high-effort adaptive thinking (`~33%` output tokens + `~26%` screenshot cache writes on Sonnet). Even so, `local-operator` cut cache-read spend by **`-20.1%`** on Sonnet (`$61.66` vs. `$77.17`) and **`-20.8%`** on Sol (`$44.77` vs. `$56.51`, `-33.9%` on `unexposed-62`), emitted **`0` HTTP 400 errors** across `16,831` `lop` requests (vs. `11` on competitors), and lowered cost per solved task by **`-24.4%`** (Sonnet) and **`-19.5%`** (Sol).

---

## 5. Separate Non-Agent Costs, Wire Audit & Protocol Disclosures

Per [`PROTOCOL.md`](PROTOCOL.md) §3, non-agent infrastructure costs are reported **separately** from the `$563.7147` agent model-token wire bill:
- **AWS EC2 worker compute (`m5.2xlarge` `us-east-1`, `$0.384/h` on-demand):** `132.66` active episode hours (`$50.94`), or `~165.46 h` (`$63.54`) including `~3 min/episode` boot/setup/teardown overhead.
- **Controller (`lop-osworld-web`, `~9.0 h`) + GitLab fixture (`lop-osworld-gitlab-21`, `~4.7 h`):** `~13.7 h` (`$5.26`). **Estimated total EC2 compute: `~$68.80`** (plus minor ephemeral EBS gp3 volume-hours, `~$2`).
- **Eval judge & user-simulator (`anthropic/claude-sonnet-4.6`):** Called directly by upstream `OSWorld-V2` on `17` judge tasks (`136` eval runs) and `5` user-sim tasks (`007, 024, 026, 034, 098`; `40` runs) outside the per-episode agent `wire_meter` proxy, so exact USD is not itemized inside `episodes.jsonl` (`~$3–$8` typical direct OpenRouter spend).
- **Wire request anomalies across `34,212` HTTP calls:**
  - `34,197` `ok=True` HTTP 200 calls — **100% `provider_reported`**.
  - `1` `ok=False` HTTP 200 disconnect drained upstream (`confirm82-sonnet55`, `claude_code`, `task_056`, `seq=128`, `BrokenPipeError` at `wall_s=3600`) — **captured and `provider_reported` (`$0.0278899`)** via PR `#4887`.
  - `2` `ok=False` HTTP 200 rejected SSE calls with `0` tokens / `0` charge (both Codex CLI: `confirm82-sol62` `task_081` `seq=120` oversized image `>30MB`; `confirm82b2-sol62` `task_079` `seq=30` `incomplete_sse_stream`).
  - `11` HTTP 400 errors (`6` Claude Code, `5` Codex CLI, `0` `local-operator`).
  - `1` HTTP 402 controller `$8.00` spend-cap refusal (`confirm82b2-sonnet55`, `lop`, `task_079`, cumulative `$8.1818`).
- **Upstream evaluator exceptions (`8 / 656` episodes = `1.22%`, `5 / 328` pairs):** All 8 completed agent execution with `100%` `provider_reported` billing: `task_025` B1 Sonnet (both arms: `Task025EvaluationError`) and `task_040` (`Task040EvaluationError: Unsupported formula function` `INDEX`/`IF`/`CHAR` on Sonnet `lop` B1+B2 and Sol both arms B1+B2).
- **Strict binary near-1.0 enforcement (`9` rows with `0.99 ≤ partial < 1.0`, all scored `binary = 0`):** Including three `0.99999` rows on `task_084` (`sonnet55` B1 `lop` & `claude_code`, B2 `claude_code`) and `0.9999` on `task_054` (`sonnet55` B1 `claude_code`).
- **Teardown verified (`2026-12-06T22:28:33Z`, `us-east-1`):** `0` running or pending EC2 instances (`i-003b53c44b846fb3b` and `i-0f1ac08ef527e7821` both `stopped`).

---

## 6. Credential-Free Reproduction & Checksums

Verify checksums and deterministically regenerate `summary.json` and all 5 vector SVGs with zero API keys:

```sh
cd benchmarks/osworld_2_1/v2.1/matched-offline82
shasum -a 256 -c SHA256SUMS
cd ../../../..
uv run --with matplotlib --with numpy python \
  benchmarks/osworld_2_1/v2.1/matched-offline82/replay.py --verify-only
```

To regenerate `summary.json` and `figures/*.svg` from scratch (byte-for-byte deterministic via `SEED = 20261206` and `svg.hashsalt = "osworld21-matched82-v1"`):

```sh
uv run --with matplotlib --with numpy python \
  benchmarks/osworld_2_1/v2.1/matched-offline82/replay.py
```

Gated upstream OSWorld 2.1 task modules and assets remain excluded from this repository; follow [`../../osworld_v2_adapter/README.md`](../../../osworld_v2_adapter/README.md) and [`../../../../docs/benchmarks/osworld_2/README.md`](../../../../docs/benchmarks/osworld_2/README.md) for licensed Hugging Face retrieval.
