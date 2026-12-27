# OSWorld 2.1 Offline-82 (Gen 35 — `local-operator 0.134.10`): Same-Model Matched Evaluation & Replicable Archive

![Figure 1 — OSWorld 2.1 Gen 35 same-model head-to-head grouped bar charts comparing local-operator 0.134.10 vs. Claude Code 2.1.337 (Claude Sonnet 5.5) and Codex CLI 0.174.0 (GPT-6.2 Sol) with 95% CIs and cPerm significance brackets.](figures/fig1_headline_bars.svg)
*Figure 1 (Lead). Same-model head-to-head grouped bar charts comparing Claude Sonnet 5.5 (`local-operator` vs. Claude Code `2.1.337`) and GPT-6.2 Sol (`local-operator` vs. Codex CLI `0.174.0`) across Mean Wire Cost/Task, Strict Binary Completion, and Mean Partial Score with arm-level 95% CIs and paired `cPerm` significance brackets (`Row 1`: Primary `offline-82`; `Row 2`: Complete Dual-Model `Dev20` canary).*

**At a glance — Headline Verdict (`local-operator 0.134.10` commit `3ebe46ae7fe` vs. Claude Code `2.1.337` & Codex CLI `0.174.0`, `408` frozen Gen 35 episodes across 4 waves, official judge/user-sim `anthropic/claude-sonnet-4.6`):**

- **Full `offline-82` Claude Sonnet 5.5 (`confirm82g35b1-sonnet55`, `82/82` pairs = `164` episodes, `41/41` counterbalanced, `100.0%` `Claude Platform on AWS`):**
  - **Conclusive `−30.0%` wire cost reduction & `−22.7%` wall-time speedup:** **`$59.25` vs. `$84.59`** (**`R = 0.7005×`**, 95% Fieller `[0.615, 0.816]`, **`cPerm p = 1.0e-5 ***`**, **`cWilc p = 2.2e-5 ***`**, cheaper on **`60/82 = 73.2%`** of tasks) and **`13.76 h` vs. `17.81 h`** active wall time (**`−22.7%`**, `cPerm p = 0.0086 **`). Replicates on strictly held-out **`unexposed-62`** (`62/62` tasks blinded across Gen 2–35) at **`−27.0%`** (**`R = 0.7297×`**, **`cPerm p = 0.00175 **`**, **`cWilc p = 0.000984 ***`**, `44/62 = 71.0%` cheaper; wall time `−21.6%`, `cPerm p = 0.0313 *`).
  - **Accuracy & `$/pass` efficiency:** Strict binary completion (`exact 1.0`) finished ahead at **`32/82 (39.0%)` vs. `31/82 (37.8%)`** (`+1.22 pp`, `disc 8 vs 7`, `p = 1.000 ns`) and mean partial checkpoint score ahead at **`72.68%` vs. `69.79%`** (`+2.89 pp`, `p = 0.421 ns`; adversarial Manski bounds `[+0.45, +4.11] pp`), reducing **wire spend per strict binary pass by `−32.1%`** (**`$1.85` vs. `$2.73`**). Zero `local-operator` wall timeouts across all `204` `lop` episodes in this archive (vs. `3` peer wall timeouts).
- **Dual-Model `g35dev20` Matched Canary (`exposed-20`, `20/20` pairs per model = `80` episodes, analyzed strictly separately from `offline-82`):**
  - **Claude Sonnet 5.5 (`20/20`):** Binary **`6/20 (30.0%)` vs. `3/20 (15.0%)`** (`+15.0 pp`, `disc 3 vs 0`), mean partial **`74.74%` vs. `65.94%`** (`+8.79 pp`, 95% boot CI `[+0.96, +17.79]`), wire cost **`$14.49` vs. `$24.12`** (**`R = 0.6007×`, `−39.9%`**, `cPerm p = 0.0018 **`, `cWilc p = 0.0042 **`, **`$/pass` `−70.0%`**).
  - **GPT-6.2 Sol (`20/20`):** Binary **`8/20 (40.0%)` vs. `5/20 (25.0%)`** (`+15.0 pp`, `disc 4 vs 1`), mean partial **`82.33%` vs. `66.10%`** (`+16.23 pp`, 95% boot CI `[+0.72, +34.17]`), wire cost **`$15.71` vs. `$17.83`** (`R = 0.8812×`, `−11.9%`, **`$/pass` `−44.9%`**).
  - **Secondary cross-model `dev20` (`40` pairs / `20` unique task clusters):** Binary **`+15.0 pp`** (`14/40` vs. `8/40`, `disc 7 vs 1`, `cPerm p = 0.108 ns`), mean partial **`+12.51 pp`** (**`cPerm p = 0.0085 **`**, **`cWilc p = 0.0135 *`**), wire cost **`R = 0.7199×`** (**`−28.0%`**, `cPerm p = 0.0011 **`, `cWilc p = 0.0010 **`).
- **Transparent Upstream OpenAI HTTP 403 Incident Disclosure (`confirm82g35b1-sol62`):** At `2026-12-27T14:54:04Z` (42 minutes into Block 1), OpenAI/OpenRouter began returning an org-level `HTTP 403` Terms-of-Service block on `openai/gpt-6.2-sol` impacting `local-operator` and Codex CLI symmetrically (`344` HTTP 403 calls across `50` `lop` and `49` Codex episodes; `claude-sonnet-5.5` and `claude-sonnet-4.6` were 100% unaffected). Across the **`27` clean scored pre-block pairs**, `local-operator` cut wire cost by **`−26.8%`** (**`R = 0.7323×`**, `$11.77` vs. `$16.08`, **`cPerm p = 9.0e-5 ***`**, **`cWilc p = 4.3e-4 ***`**, `22/27 = 81.5%` cheaper; `21` unexposed pairs: **`R = 0.6993×`, `−30.1%`, `p = 3.8e-4 ***`**), with binary `11/27` vs. `12/27` (`8/21` vs. `8/21` on unexposed). Planned multi-block `K = 3` confirmation was halted after `confirm82g35b1-sonnet55` completed cleanly at `82/82`.
- **Honest `PROTOCOL.md §5` Claim-Gate Verdict:** On full `offline-82` Claude Sonnet 5.5, **cost superiority is conclusively established (`p = 1.0e-5 ***` / `2.2e-5 ***`, clearing even the strict OBF Look-1 Bonf `×2` boundary `p ≤ 8.0e-5` in a single block)** alongside `+1.22 pp` binary and `+2.89 pp` partial directional leads (`p > 0.05 ns` at `K = 1`). Accordingly, **the strict [`PROTOCOL.md §5`](PROTOCOL.md) simultaneous conjunction gate requiring binary lower bound `> 0` AND cost upper bound `< 1` on `offline-82` is not claimed**.

Every number and vector figure below is deterministically regenerated from sanitized [`episodes.jsonl`](episodes.jsonl) via credential-free [`replay.py`](replay.py) into [`summary.json`](summary.json) with complete pins, parameters, and receipts in [`run_identity.json`](run_identity.json) and [`SHA256SUMS`](SHA256SUMS).

---

## 1. Cost × Performance Frontier & Supporting Publication Figures (Deterministic Vector SVGs)

![Figure 2 — OSWorld 2.1 Gen 35 combined Cost × Performance frontier matrix showing paired Peer CLI to local-operator trajectories for strict binary completion (A) and mean partial score (B).](figures/fig2_cost_vs_performance_frontier.svg)
*Figure 2. Combined Cost × Performance frontier matrix (`A`: strict binary completion; `B`: mean partial checkpoint score; upper-left = better and cheaper). Open circles = Peer CLI (`Claude Code` / `Codex CLI`), filled circles = `local-operator 0.134.10`, arrows = exact paired shifts on identical tasks.*

![Figure 3 — Pooled wire spend ratio R forest plot with exact Student-t paired Fieller 95% CIs across all 8 splits (A) and cost per strict binary pass across 5 cohorts (B).](figures/fig3_spend_ratio_and_cost_per_pass.svg)
*Figure 3. Pooled wire spend ratios `R = sum(lop) / sum(peer)` with exact Student-t Fieller 95% CIs and `cPerm`/`cWilc` significance (`A`), and wire spend per exact 1.0 binary pass `$/pass` (`B`).*

![Figure 4 — Paired episode wire cost scatter, exact OpenRouter billing decomposition, and normalized offline-82 Sonnet 5.5 runtime efficiency.](figures/fig4_paired_cost_and_efficiency.svg)
*Figure 4. Log-log matched-pair episode wire cost scatter on `offline-82` Sonnet 5.5 (`A`, all `82/82` pairs from `$0.05`) and companion `dev20` + pre-403 Sol subsets (`B`), exact OpenRouter billing composition (`C`), and `offline-82` efficiency profile relative to Claude Code `2.1.337` (`D`).*

![Figure 5 — Cohort accuracy forest plots, 82-task partial-score delta waterfall, and complete 408-episode execution integrity audit.](figures/fig5_accuracy_cohorts_and_waterfalls.svg)
*Figure 5. Paired strict binary (`A`) and mean partial (`B`) delta forest plots with 95% bootstrap CIs, per-task paired partial-score delta waterfall across all `82` tasks of `confirm82g35b1-sonnet55` (`C`), and complete `408`-episode status & integrity audit (`D`).*

---

## 2. Complete Statistical Results & Sensitivity Analyses

### 2.1 Primary `offline-82` Confirmation (`confirm82g35b1-sonnet55`, Claude Sonnet 5.5 vs. Claude Code `2.1.337`)

| Split / Sensitivity | `n_pairs` | Strict Binary (`exact 1.0`) · Δ (`95% boot CI`; `cPerm p`) | Discordant (`both/lop/cc/neither`) | Mean Partial · Δ (`95% boot CI`; `cPerm` / `cWilc p`) | Wire Spend (`lop` vs. `cc`) · `R` (`95% Fieller CI`) | Cost `cPerm p` / `cWilc p` | Cheaper | USD / Solved | Wall Time (`lop` vs. `cc`, `cPerm p`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`all-82` ITT** *(primary)* | `82` | **32/82 (39.0%)** vs. 31/82 (37.8%) · **+1.22 pp** `[-7.32, +9.76]` (`1.000 ns`) | `24 / 8 / 7 / 43` | **72.68%** vs. 69.79% · **+2.89 pp** `[-3.97, +9.88]` (`0.421` / `0.726 ns`) | **$59.25** vs. $84.59 · **`0.7005×`** (`-30.0%`) `[0.615, 0.816]` | **`1.0e-5 ***`** / **`2.2e-5 ***`** | **60/82 (73.2%)** | **$1.85** vs. $2.73 (`-32.1%`) | **13.76 h** vs. 17.81 h (`-22.7%`, **`0.0086 **`**) |
| **`all-82` Manski worst / best** (`1 lop`, `2 cc` unscored) | `82` | `[-1.22, +2.44] pp` | — | **`[+0.45, +4.11] pp`** | *(all real wire USD)* | — | — | — | — |
| `all-scored` *(excl. `t025`, `t040`)* | `80` | **32/80 (40.0%)** vs. 31/80 (38.8%) · **+1.25 pp** `[-8.75, +10.00]` (`1.000 ns`) | `24 / 8 / 7 / 41` | **73.52%** vs. 71.53% · **+1.99 pp** `[-4.90, +8.91]` (`0.579` / `0.894 ns`) | **$58.18** vs. $83.28 · **`0.6986×`** (`-30.1%`) `[0.612, 0.816]` | **`3.0e-5 ***`** / **`3.3e-5 ***`** | **58/80 (72.5%)** | **$1.82** vs. $2.69 (`-32.3%`) | **13.59 h** vs. 17.65 h (`-23.0%`, **`0.0091 **`**) |
| `strict-parity` *(also excl. `t102` 1 unbilled SSE)* | `79` | **32/79 (40.5%)** vs. 31/79 (39.2%) · **+1.27 pp** `[-8.86, +11.39]` (`1.000 ns`) | `24 / 8 / 7 / 40` | **73.95%** vs. 71.93% · **+2.01 pp** `[-4.83, +8.90]` (`0.580` / `0.894 ns`) | **$57.31** vs. $82.41 · **`0.6954×`** (`-30.5%`) `[0.609, 0.813]` | **`2.0e-5 ***`** / **`3.6e-5 ***`** | **57/79 (72.2%)** | **$1.79** vs. $2.66 (`-32.6%`) | **13.42 h** vs. 17.48 h (`-23.2%`, **`0.0089 **`**) |
| **`unexposed-62` ITT** *(blinded)* | `62` | 25/62 (40.3%) vs. 26/62 (41.9%) · −1.61 pp `[-12.90, +9.68]` (`1.000 ns`) | `20 / 5 / 6 / 31` | **71.58%** vs. 69.13% · **+2.46 pp** `[-6.44, +11.17]` (`0.589` / `0.708 ns`) | **$44.05** vs. $60.36 · **`0.7297×`** (`-27.0%`) `[0.622, 0.891]` | **`0.00175 **`** / **`9.8e-4 ***`** | **44/62 (71.0%)** | **$1.76** vs. $2.32 (`-24.1%`) | **9.71 h** vs. 12.39 h (`-21.6%`, **`0.0313 *`**) |
| `unexposed-62` Scored | `60` | 25/60 (41.7%) vs. 26/60 (43.3%) · −1.67 pp `[-11.67, +8.33]` (`1.000 ns`) | `20 / 5 / 6 / 29` | **72.67%** vs. 71.43% · **+1.24 pp** `[-7.72, +9.77]` (`0.788` / `0.891 ns`) | **$42.97** vs. $59.06 · **`0.7277×`** (`-27.2%`) `[0.618, 0.893]` | **`0.00175 **`** / **`0.00153 **`** | **42/60 (70.0%)** | **$1.72** vs. $2.27 (`-24.3%`) | **9.54 h** vs. 12.23 h (`-22.0%`, **`0.0308 *`**) |
| `exposed-20` in Block 1 | `20` | **7/20 (35.0%)** vs. 5/20 (25.0%) · **+10.00 pp** `[-10.00, +30.00]` (`0.625 ns`) | `4 / 3 / 1 / 12` | **76.08%** vs. 71.83% · **+4.25 pp** `[-2.86, +13.11]` (`0.319` / `0.969 ns`) | **$15.20** vs. $24.22 · **`0.6276×`** (`-37.2%`) `[0.503, 0.830]` | **`0.00290 **`** / **`0.00422 **`** | **16/20 (80.0%)** | **$2.17** vs. $4.84 (`-55.2%`) | **4.05 h** vs. 5.42 h (`-25.3%`, `0.168 ns`) |
| Order check: `lop`-first | `41` | 14/41 (34.1%) vs. 14/41 (34.1%) · +0.00 pp (`1.000 ns`) | `11 / 3 / 3 / 24` | **70.02%** vs. 66.22% · **+3.80 pp** (`0.495` / `0.487 ns`) | **$29.15** vs. $41.23 · **`0.7070×`** (`-29.3%`) `[0.569, 0.908]` | **`0.00593 **`** / **`0.00601 **`** | **29/41 (70.7%)** | **$2.08** vs. $2.94 (`-29.3%`) | **5.78 h** vs. 8.23 h (`-29.8%`, **`0.0172 *`**) |
| Order check: `peer`-first | `41` | **18/41 (43.9%)** vs. 17/41 (41.5%) · **+2.44 pp** (`1.000 ns`) | `13 / 5 / 4 / 19` | **75.34%** vs. 73.35% · **+1.99 pp** (`0.680` / `0.796 ns`) | **$30.10** vs. $43.36 · **`0.6942×`** (`-30.6%`) `[0.596, 0.863]` | **`6.8e-4 ***`** / **`0.00114 **`** | **31/41 (75.6%)** | **$1.67** vs. $2.55 (`-34.4%`) | **7.98 h** vs. 9.58 h (`-16.7%`, `0.175 ns`) |

Notice the symmetric counterbalancing check: `lop`-first (`R = 0.7070×`, `p = 0.0059 **`) and `peer`-first (`R = 0.6942×`, `p = 6.8e-4 ***`) produce virtually identical `~30%` cost savings, proving the savings are independent of execution order.

### 2.2 Companion Dual-Model `g35dev20` Canary & Truncated Pre-403 `confirm82g35b1-sol62`

| Wave & Split | `pairs / clusters` | Strict Binary (`exact 1.0`) · Δ (`95% boot CI`; `cPerm p`) | Discordant | Mean Partial · Δ (`95% boot CI`; `cPerm` / `cWilc p`) | Wire Spend · `R` (`95% Fieller CI`) | Cost `cPerm p` / `cWilc p` | Cheaper | USD / Solved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`g35dev20-sonnet55`** (`exposed-20`) | `20 / 20` | **6/20 (30.0%)** vs. 3/20 (15.0%) · **+15.00 pp** `[+0.00, +30.00]` (`0.251 ns`) | `3 / 3 / 0 / 14` | **74.74%** vs. 65.94% · **+8.79 pp** `[+0.96, +17.79]` (`0.067` / `0.151 ns`) | **$14.49** vs. $24.12 · **`0.6007×`** (`-39.9%`) `[0.471, 0.795]` | **`0.00178 **`** / **`0.00422 **`** | **16/20 (80.0%)** | **$2.41** vs. $8.04 (`-70.0%`) |
| **`g35dev20-sol62`** (`exposed-20`) | `20 / 20` | **8/20 (40.0%)** vs. 5/20 (25.0%) · **+15.00 pp** `[-5.00, +35.00]` (`0.375 ns`) | `4 / 4 / 1 / 11` | **82.33%** vs. 66.10% · **+16.23 pp** `[+0.72, +34.17]` (`0.089` / `0.142 ns`) | **$15.71** vs. $17.83 · **`0.8812×`** (`-11.9%`) `[0.633, 1.095]` | `0.258 ns` / `0.154 ns` | **13/20 (65.0%)** | **$1.96** vs. $3.57 (`-44.9%`) |
| *Cross-model `g35dev20`‡ (secondary)* | `40 / 20` | **14/40 (35.0%)** vs. 8/40 (20.0%) · **+15.00 pp** `[+2.50, +30.00]` (`0.108 ns`) | `7 / 7 / 1 / 25` | **78.53%** vs. 66.02% · **+12.51 pp** `[+4.56, +20.79]` (**`0.0085 **`** / **`0.0135 *`**) | **$30.20** vs. $41.95 · **`0.7199×`** (`-28.0%`) `[0.618, 0.838]` | **`0.00107 **`** / **`0.00102 **`** | **29/40 (72.5%)** | **$2.16** vs. $5.24 (`-58.9%`) |
| **`confirm82g35b1-sol62` Pre-403 Clean†** | `27 / 27` | 11/27 (40.7%) vs. 12/27 (44.4%) · −3.70 pp `[-22.22, +14.81]` (`1.000 ns`) | `8 / 3 / 4 / 12` | 65.31% vs. 74.67% · −9.37 pp `[-25.60, +6.46]` (`0.276` / `0.265 ns`) | **$11.77** vs. $16.08 · **`0.7323×`** (`-26.8%`) `[0.614, 0.845]` | **`9.0e-5 ***`** / **`4.3e-4 ***`** | **22/27 (81.5%)** | **$1.07** vs. $1.34 (`-20.1%`) |
| **`confirm82g35b1-sol62` Pre-403 Unexp†** | `21 / 21` | 8/21 (38.1%) vs. 8/21 (38.1%) · +0.00 pp `[-23.81, +23.81]` (`1.000 ns`) | `5 / 3 / 3 / 10` | 61.16% vs. 69.39% · −8.23 pp `[-27.59, +11.62]` (`0.440` / `0.385 ns`) | **$8.70** vs. $12.44 · **`0.6993×`** (`-30.1%`) `[0.551, 0.839]` | **`3.8e-4 ***`** / **`6.1e-4 ***`** | **17/21 (81.0%)** | **$1.09** vs. $1.55 (`-30.1%`) |
| `confirm82g35b1-sol62` All-82 ITT *(incl. 403s)* | `82 / 82` | 12/82 (14.6%) vs. 12/82 (14.6%) · +0.00 pp (`1.000 ns`) | `8 / 4 / 4 / 66` | 26.21% vs. 27.87% · −1.66 pp (`0.676` / `0.681 ns`) | **$16.10** vs. $20.79 · **`0.7743×`** (`-22.6%`) `[0.580, 0.999]` | **`0.0478 *`** / **`0.0112 *`** | `27/82` *(44 tied `$0`)* | **$1.34** vs. $1.73 (`-22.6%`) |

---

## 3. Exact OpenRouter Billing Decomposition & Gen 35 Mechanics

All **`15,406 / 15,406`** priced API calls (`15,405` accepted HTTP 200 calls plus `1` drained wall-timeout call on `g35dev20-sol62` `task_048` Codex) across all 4 frozen Gen 35 waves reconcile to OpenRouter `provider_reported_usd` with **max per-request absolute residual `1.11e-16` (IEEE-754 machine epsilon; zero rate-card fallbacks)** at `$2.00` fresh input, `$0.10` cache read, `$2.50` 5m cache write, `$4.00` 1h cache write, and `$10.00` output per 1M tokens (plus exact per-request `>272,000` input-token long-context pricing on `openai/gpt-6.2-sol`: `$4.00 / $0.20 / $5.00 / $8.00 / $15.00` per 1M tokens). All **`10,265 / 10,265`** priced Sonnet 5.5 requests (`7,935` in `offline-82` + `2,330` in `dev20`) were served `100.0%` by **`Claude Platform on AWS`**.

| Arm | Total Wire USD | Fresh Input | Cache Read (`%` share) | 5m Cache Write | Output + Thinking | Accepted Reqs (`ok`) | True Prefix Wipes (USD) | Wall Hours | Gen 35 WEV Fast-Exit / Cold CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`offline-82` Sonnet · `lop 0.134.10`** (`82`) | **$59.25** | **$0.016** | **$20.43** (`96.78%`) | **$17.00** | **$21.80** | **3,708** | `4` (**$0.25**) | **13.76 h** | `82/82` WEV (`13` fast-exit) · **`0` cold CV** |
| **`offline-82` Sonnet · Claude Code `2.1.337`** (`82`) | $84.59 | $0.027 | $36.90 (`97.63%`) | $22.40 | $25.26 | 4,227 | `4` ($1.11) | 17.81 h | — |
| **`dev20` Sonnet · `lop 0.134.10`** (`20`) | **$14.49** | **$0.004** | **$5.03** (`96.77%`) | **$4.20** | **$5.26** | **1,006** | `0` (**$0.00**) | **4.29 h** | `20/20` WEV (`2` fast-exit) · **`0` cold CV** |
| **`dev20` Sonnet · Claude Code `2.1.337`** (`20`) | $24.12 | $0.006 | $11.82 (`98.05%`) | $5.86 | $6.44 | 1,324 | `0` ($0.00) | 5.74 h | — |
| **`dev20` Sol · `lop 0.134.10`** (`20`) | **$15.71** | **$0.007** | **$5.82** (`96.56%`) | **$5.18** | $4.69 | **1,155** | `3` ($0.23) | 4.29 h | `19/20` WEV (`3` fast-exit) · **`0` cold CV** |
| **`dev20` Sol · Codex CLI `0.174.0`** (`20`) | $17.83 | $0.067 | $9.04 (`97.68%`) | $5.29 | **$3.43** | 1,245 | `0` ($0.00) | **4.08 h** | — |

- **Why Gen 35 cut Sonnet 5.5 `offline-82` spend by `−30.0%` and wall time by `−22.7%`:**
  - **Smaller live context & cache-preserving warm evidence verification (WEV):** Replacing cold verifier calls (`$0.00` cold CV spend across all `408` episodes) with in-session warm-cache evidence verification (`82/82` episodes, `13/82` clean fast-exits), adaptive output/context compaction, and `$0` local CAD/slide preflight cut cache-read spend by **`−44.6%`** (`$20.43` vs. `$36.90`), 5m cache-write spend by **`−24.1%`** (`$17.00` vs. `$22.40`), output/thinking spend by **`−13.7%`** (`$21.80` vs. `$25.26`), and accepted API calls by **`−12.3%`** (`3,708` vs. `4,227`).
  - **Long-horizon uncapped safety preserved:** Generalizable improvements across PRs `#5562`–`#5989` explicitly keep normal interactive TUI, Desktop, and Mobile sessions uncapped for 8–24+ hour workflows (`#5622` stops automatic completion checks from capping uncapped turns; `#5627` counts continuation limits only while a run makes no progress).

---

## 4. Complete Run Metadata, Parameters & Replicability Details

All exact hashes, parameters, seeds, execution windows, and receipts are machine-readable in [`run_identity.json`](run_identity.json):

### 4.1 Software, Benchmark & Runner Pins

| Component | Exact Version / Revision | SHA-256 Digest |
| :--- | :--- | :--- |
| **`local-operator` source** | `damianvtran/local-operator` `v0.134.10` (`3ebe46ae7fe2a38cc70ddb45406a7583c09efb64`) | — |
| **`local-operator` wheel** | `local_operator-0.134.10-py3-none-any.whl` | `ef474f481804c86da454c5eb60e20607dce631b685912466cbbdf54eec649c24` |
| **Claude Code CLI** | `claude` `2.1.337` | `e102f5752019657477a0f39f9c8eed2bab7bf99e6adbbe4be10f939a8990e282` |
| **Codex CLI bundle** | `codex-0.174.0-bundle.tar.gz` (`0.174.0`) | `76115c50da4ac1b4d927ff6472b95ea128d05cf6a7316e194ebd1ba9f4b0c4c7` |
| **Upstream `OSWorld-V2`** | `3d778a3c9a34a079316f70df023b166700445792` (`osworld-v2.1`) | Framework `325ab352...` · Tasks `0a1aadad...` · Assets `384b3834...` · Web `60c89fe6...` · Guest `a3cc3f0c...` |
| **Offline-82 manifest** | `OSWorld-V2/evaluation_examples/test_v2_offline_no_internet.json` | `a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257` |
| **Task hashes manifest** | `OSWorld-V2/benchmark_releases/osworld-v2.1.task_hashes.json` | `c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb` |
| **Frozen exposed-20 split** | `benchmarks/osworld_2_1/offline20-v21-candidate.json` | `383e125d0beb14572e7554a0b473e4f2a0f585d3199661c0e4303e25bc847145` |
| **Pre-registration** | `confirm82_g35_preregistration.json` (frozen `2026-12-27T14:07:00Z`) | `f1be56853a9888177f275f1de948090e5e50d5fc4c45d34c2f3d761681e224dc` |
| **Controller scripts** | `run_matched_osworld21.py` / `run_interleaved_pair_osworld21.py` / `openrouter_proxy.py` | `5ae88ed4...` / `0a9d327a...` / `ccc04c8d...` |

### 4.2 Guest Environment, Shared Harness Parameters & Verbatim CLI Template

- **Guest VM & isolation:** AWS `us-east-1`, AMI `ami-01017272139e01feb`, `m5.2xlarge`, `120 GB` gp3 EBS, `1920×1080` display, fresh isolated VM per episode, read-only per-episode `task_dir/env_cache` symlink deleted after `env.close()`, per-task advisory flock, dedicated GitLab lock on `task_026` acquired before `t0`.
- **Budgets & metering:** `wall_s = 3600.0`, `max_usd = 8.0` (controller-side HTTP 402 enforcement in per-episode loopback `wire_meter` proxy with symmetric `256 MiB` request-body cap; `0` HTTP 400s and `0` spend-cap refusals across all `408` episodes), `reasoning_effort = high`, `tool_surface_mode = stock` (native shell/file tools alongside identical pinned `local_operator.evaluation.desktop_mcp` stdio server).
- **Eval judge & user-simulator:** `anthropic/claude-sonnet-4.6` via `https://openrouter.ai/api/v1` (`17` judge tasks, `5` user-sim tasks `007, 024, 026, 034, 098`, `37` web fixture tasks, `1` self-hosted GitLab fixture `026`).
- **Sanitized CLI invocation template used for all four waves:**

```sh
python run_interleaved_pair_osworld21.py \
  --pair-wave <WAVE> --peer-harness <claude_code|codex> --tool-surface-mode stock \
  --tasks <test_v2_offline_no_internet.json|offline20-v21-candidate.json> \
  --task-manifest OSWorld-V2/benchmark_releases/osworld-v2.1.task_hashes.json \
  --task-manifest-sha256 c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb \
  --seed <WAVE_SEED> --model <claude-sonnet-5-5|gpt-6.2-sol> --reasoning-effort high \
  --wheel local_operator-0.134.10-py3-none-any.whl --wall-s 3600 --max-usd 8.0 \
  --completion-verification auto --verifier-rounds 0 --warm-audit-rounds 0 \
  --verifier-max-commands 5 --verifier-wall-s 135 --verifier-reasoning-effort adaptive \
  --no-verifier-challenge-on-inconclusive --compaction-threshold-tokens 0 \
  --max-parallel-pairs <12|10> --instance-type m5.2xlarge \
  --judge-provider openai_compatible --judge-base-url https://openrouter.ai/api/v1 \
  --judge-model anthropic/claude-sonnet-4.6
```

### 4.3 Wave Schedule, Seeds, UTC Windows & Separate Non-Agent Costs

| Wave | Role | Model / Peer | PRNG Seed | Order Balance | Parallelism | UTC Execution Window | Worker Hours | Agent Wire USD |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `confirm82g35b1-sonnet55` | Primary `offline-82` (B1) | `claude-sonnet-5-5` / `claude_code` | `osworld21-g35-b1-sonnet55-20261227` | `41 / 41` | `12` | `2026-12-27T14:51:46Z .. 18:18:13Z` | `31.56 h` | `$143.84` |
| `confirm82g35b1-sol62` | Truncated `offline-82`† (B1) | `gpt-6.2-sol` / `codex` | `osworld21-g35-b1-sol62-20261227` | `41 / 41` | `12` | `2026-12-27T14:12:12Z .. 15:54:16Z` | `11.26 h` | `$36.89` |
| `g35dev20-sonnet55` | `dev20` Canary | `claude-sonnet-5-5` / `claude_code` | `osworld21-g35-dev20-sonnet55-20261227` | `10 / 10` | `10` | `2026-12-27T10:37:00Z .. 13:32:21Z` | `10.03 h` | `$38.61` |
| `g35dev20-sol62` | `dev20` Canary | `gpt-6.2-sol` / `codex` | `osworld21-g35-dev20-sol62-20261227` | `10 / 10` | `10` | `2026-12-27T10:37:00Z .. 12:52:36Z` | `8.36 h` | `$33.54` |

- **Separate non-agent costs (per [`PROTOCOL.md §3`](PROTOCOL.md)):**
  - **AWS EC2 compute (`m5.2xlarge` `us-east-1`, `$0.384/h` on-demand):** `61.22 h` exact worker episode elapsed time (`$23.51`), or `81.62 h` (`$31.34`) adding a conservative `+3 min/episode` boot/teardown buffer across all `408` episodes; plus controller (`~7.82 h`) and GitLab fixture (`~7.57 h`) = `$5.91` -> **estimated total EC2 compute upper bound `~$37.25`** (plus minor ephemeral EBS gp3 volume-hours, `~$1.50`).
  - **Direct judge & user-simulator (`anthropic/claude-sonnet-4.6`):** Invoked directly by upstream `OSWorld-V2` outside the per-episode agent `wire_meter` proxy (`~$2–$5` typical spend across these 4 waves, not itemized inside `episodes.jsonl`).
- **Wire request & exception audit across all `15,752` HTTP calls:**
  - `15,406` priced calls (`15,405` accepted HTTP 200 calls + `1` drained wall-timeout call on `g35dev20-sol62` `task_048` Codex; `100.0%` `provider_reported`, `0` unknown-cost accepted calls, `0` rate-card fallbacks, `0` HTTP 400s, `0` spend-cap refusals).
  - `344` upstream OpenAI/OpenRouter `HTTP 403` ToS refusals on `confirm82g35b1-sol62` starting `2026-12-27T14:54:04Z` (`$0.00`).
  - `2` transient non-priced failures on `confirm82g35b1-sonnet55` (`task_102` `lop` `seq=17` `incomplete_sse_stream`, excluded in `strict-parity`; `task_005` `claude_code` `seq=10` `HTTP 502` Bad Gateway, cleanly retried).
  - `5` upstream evaluator exceptions across `408` episodes (`task_025` unreadable PDF fields on Claude Code in `offline-82`; `task_040` `Unsupported formula function: INDEX` on both arms in `offline-82` Sonnet and `offline-82` Sol) — all `5` ran to full execution with exact `provider_reported` USD recovered from `wire_ledger.jsonl` and scored strictly `0.0` in ITT.
  - `4` near-1.0 rows (`0.99 ≤ partial < 1.0`, including `0.99999` on `task_084` `lop` and `0.99951` on `task_084` Claude Code) — all strictly scored `binary = 0`.
- **AWS EC2 teardown verified (`2026-12-27T18:25:35Z`, `us-east-1`):** `[]` pending, running, or stopping EC2 instances (`i-003b53c44b846fb3b` and `i-0f1ac08ef527e7821` both `stopped`).

---

## 5. Credential-Free Reproduction & Checksums

Verify checksums and deterministically regenerate `summary.json` and all 5 vector SVGs into a temporary directory without mutating the repo (zero API keys; reproduced byte-for-byte on Python `3.12` with `matplotlib==3.11.2` and `numpy==2.5.5`):

```sh
(
  set -eu
  kit=benchmarks/osworld_2_1/v2.1/matched-offline82
  out=$(mktemp -d)
  (cd "$kit" && shasum -a 256 -c SHA256SUMS)
  MPLBACKEND=Agg uv run --no-project --python 3.12 \
    --with matplotlib==3.11.2 --with numpy==2.5.5 python \
    "$kit/replay.py" --verify-only
  MPLBACKEND=Agg uv run --no-project --python 3.12 \
    --with matplotlib==3.11.2 --with numpy==2.5.5 python \
    "$kit/replay.py" --out-json "$out/summary.json" --fig-dir "$out/figures"
  cmp "$kit/summary.json" "$out/summary.json"
  for f in "$kit"/figures/*.svg; do cmp "$f" "$out/figures/${f##*/}"; done
  printf 'Replay matches the published archive byte-for-byte; outputs: %s\n' "$out"
)
```

Add `--also-png` for 200-DPI raster inspection copies inside `$out/figures` (`SEED = 20261227`, `N_BOOT = 10,000`, `N_PERM = 100,000`, `svg.hashsalt = "osworld21-matched82-gen35-v0.134.10-v1"`).

Gated upstream OSWorld 2.1 task modules and assets remain excluded from this repository; follow [`../../../osworld_v2_adapter/README.md`](../../../osworld_v2_adapter/README.md) and [`../../../../docs/benchmarks/osworld_2/README.md`](../../../../docs/benchmarks/osworld_2/README.md) for licensed Hugging Face retrieval.
