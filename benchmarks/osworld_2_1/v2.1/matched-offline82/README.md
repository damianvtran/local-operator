# OSWorld 2.1 Gen 35: same-model matched evaluation (local-operator 0.134.10)

Study `osworld21-offline82-gen35-v0.134.10` · `local-operator 0.134.10` (commit `3ebe46ae7fe`) against Claude Code 2.1.337 and Codex CLI 0.174.0 · official judge and user simulator `anthropic/claude-sonnet-4.6` · 408 episodes in 4 waves, December 2026.

## Summary

Local Operator and the first-party CLI for the same model were run on the same OSWorld 2.1 tasks, on the same VM image, with the same desktop tools and the same judge. Across 408 episodes in four waves, Local Operator spent 30.0% less on model calls on the primary 82-task pairs and scored ahead, though the 82-pair accuracy difference is not statistically significant. On the 20-task dual-model canary, pooled across both models (40 pairs), it was both significantly more accurate (+12.5 pp mean partial score, p = 0.0085) and significantly cheaper (−28.0% wire cost, p = 0.0011).

![Bar charts comparing Local Operator 0.134.10 with Claude Code 2.1.337 and Codex CLI 0.174.0 on OSWorld 2.1: mean partial score and wire cost per task, on the dual-model canary and on the primary offline-82 pairs, with 95% confidence intervals and significance brackets.](figures/fig1_headline_bars.svg)
**Figure 1. Better and cheaper.** Top row: the dual-model canary, 40 matched pairs on 20 tasks (accuracy +12.5 pp, p = 0.0085; wire cost −28.0%, p = 0.0011). Bottom row: the primary offline-82 pairs, Claude Sonnet 5.5 vs Claude Code 2.1.337 (wire cost −30.0%, p = 1.0e-5; wall time −22.7%, p = 0.0086; cost per solved task −32.1%; accuracy ahead, not significant, p = 0.421). Whiskers are 95% confidence intervals of each arm's mean; brackets carry the two-sided paired permutation p-value.

## The short version

- **Cheaper on the primary pairs.** 30.0% less wire cost (p = 1.0e-5) and 22.7% less wall time (p = 0.0086) across 82 matched tasks.
- **Accuracy ahead, not significant.** Mean partial score 72.7% vs 69.8% (+2.9 pp, p = 0.421) and strict completion 39.0% vs 37.8%: ahead, not significant at 82 pairs.
- **Both at once.** Pooled across both models, the 40-pair dual-model canary is 12.5 pp more accurate (p = 0.0085) and 28.0% cheaper (p = 0.0011).
- **Cheaper per solved task.** $1.85 vs $2.73 (−32.1%) on the primary pairs; $2.16 vs $5.24 (−58.9%) on the dual-model canary.
- **Held out.** On 62 tasks never inspected during development, cost fell 27.0% (p = 0.0017). Mean partial score was ahead, not significant (+2.5 pp, p = 0.589); strict binary was 40.3% vs 41.9%.

## Headline results

| Comparison | Pairs | Wire cost (LO vs peer) | Saving | p | Mean partial (LO vs peer) | Δ | p | Strict binary (LO vs peer) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dual-model canary · both models pooled** *(secondary)* | 40 | $0.75 vs $1.05 | −28.0% ** | 0.0011 | 78.5% vs 66.0% | +12.5 pp ** | 0.0085 | 35.0% vs 20.0% |
| Dual-model canary · Claude Sonnet 5.5 | 20 | $0.72 vs $1.21 | −39.9% ** | 0.0018 | 74.7% vs 65.9% | +8.8 pp | 0.067 | 30.0% vs 15.0% |
| Dual-model canary · GPT-6.2 Sol | 20 | $0.79 vs $0.89 | −11.9% | 0.258 | 82.3% vs 66.1% | +16.2 pp | 0.089 | 40.0% vs 25.0% |
| **Primary offline-82 · Claude Sonnet 5.5** | 82 | $0.72 vs $1.03 | −30.0% *** | 1.0e-5 | 72.7% vs 69.8% | +2.9 pp | 0.421 | 39.0% vs 37.8% |
| Held-out unexposed-62 | 62 | $0.71 vs $0.97 | −27.0% ** | 0.0017 | 71.6% vs 69.1% | +2.5 pp | 0.589 | 40.3% vs 41.9% |
| GPT-6.2 Sol offline-82 · pre-403 clean † | 27 | $0.44 vs $0.60 | −26.8% *** | 9.0e-5 | 65.3% vs 74.7% | −9.4 pp | 0.276 | 40.7% vs 44.4% |

Cost is metered OpenRouter wire spend per task. Stars: * p < 0.05, ** p < 0.01, *** p < 0.001 (two-sided paired permutation test over task pairs); no strict-binary difference is significant in any row (p > 0.10).
Rows 1–3 are the exposed-20 dev canary (secondary analysis, never pooled with offline-82). Row 4 is the pre-registered primary endpoint. † Early-finishing subset truncated by the upstream 403 block.

Column meanings: LO = Local Operator; Saving = percentage change in wire cost versus the peer harness.

## The double win: the dual-model canary

The canary runs the 20 exposed dev tasks on both models, 20 matched pairs each. It is a secondary analysis on tasks seen during development and is never pooled with offline-82.

Pooled across both models (40 pairs on 20 task clusters) Local Operator is both more accurate and cheaper. Mean partial score is 78.5% vs 66.0% (+12.5 pp, p = 0.0085) and wire cost 28.0% lower (p = 0.0011), with $2.16 vs $5.24 per solved task. Per model the two effects split. On Claude Sonnet 5.5 the cost is 39.9% lower (p = 0.0018) with a +8.8 pp partial score (p = 0.067). On GPT-6.2 Sol the partial score is +16.2 pp higher (p = 0.089) with cost 11.9% lower (not significant). Strict binary completion is ahead on both models (+15.0 pp each) and not significant at 20 pairs per model (p = 0.251 and p = 0.375).

## Cost and accuracy together

All three plotted cohorts move up and to the left: lower wire cost per task and an equal or higher score on the same tasks, for strict binary completion (A) and for mean partial score (B).

![Paired cost × performance trajectories from each peer CLI to Local Operator for strict binary completion (A) and mean partial score (B); up and to the left is better.](figures/fig2_cost_vs_performance_frontier.svg)
**Figure 2. Cost × performance.** Each arrow moves one cohort from the peer harness (open circle) to Local Operator (filled circle) on identical tasks: lower cost, equal or higher score, in every plotted cohort.

## Cost

All four OpenRouter billing components are lower on offline-82 (Claude Sonnet 5.5): cache read −44.6% ($20.43 vs $36.90), 5-minute cache write −24.1% ($17.00 vs $22.40), output and thinking −13.7% ($21.80 vs $25.26), and fresh input −39.8% ($0.016 vs $0.027). Local Operator also made 12.3% fewer accepted requests (3,708 vs 4,227) and hit zero wall-time timeouts across its 204 episodes, against 3 for the peer. The mechanism: a smaller live context, evidence verification against the warm prompt cache instead of cold verifier calls, and a local preflight that keeps avoidable work off the wire.

![Forest plot of pooled wire-spend ratios with 95% Fieller intervals across eight cohorts (A), and wire spend per strictly solved task across five cohorts (B).](figures/fig3_spend_ratio_and_cost_per_pass.svg)
**Figure 3. Spend ratios.** Panel A: pooled spend ratio R (Local Operator ÷ peer) with 95% Fieller intervals; R < 1 means Local Operator spent less. Panel B: wire spend per strict binary pass.

![Paired episode cost scatter, OpenRouter billing components for every arm, and the offline-82 efficiency profile.](figures/fig4_paired_cost_and_efficiency.svg)
**Figure 4. Where the money went.** Paired per-episode cost (A, B), the OpenRouter billing components (C; fresh input is the thin unlabelled band at the end of each bar), and the offline-82 efficiency profile against Claude Code 2.1.337 (D).

## Accuracy

On the primary offline-82 pairs strict binary completion is 39.0% vs 37.8% (32/82 vs 31/82, +1.2 pp, p = 1.000) and mean partial score is 72.7% vs 69.8% (+2.9 pp, p = 0.421). Both are ahead; neither is statistically significant at 82 pairs.

Per task, Local Operator solved 8 tasks that the peer did not and the peer solved 7 that Local Operator did not. Across the three complete same-model waves (offline-82 and the two dev20 canary waves) that is 15 tasks won against 8 lost at strict binary completion.

![Paired strict-binary and mean-partial delta forest plots across eight cohorts, a per-task partial-score count summary, and the 408-episode execution audit.](figures/fig5_accuracy_cohorts_and_waterfalls.svg)
**Figure 5. Accuracy and execution audit.** Paired accuracy deltas per cohort (A, B), per-task partial-score outcomes on offline-82 (C), and the status of all 408 episodes (D).

## What we do not claim

- The offline-82 accuracy difference is not statistically significant (+1.2 pp strict, p = 1.000; +2.9 pp partial, p = 0.421). No significant loss is not equivalence.
- The strict PROTOCOL.md §5 conjunction gate (binary lower bound above zero and cost upper bound below one on offline-82) is not claimed. One block (K = 1) was run.
- The pooled dual-model canary is a secondary analysis on the exposed-20 dev tasks (20 clusters, 40 pairs). It is never pooled with offline-82 and is not the pre-registered primary endpoint.
- The GPT-6.2 Sol offline-82 wave was truncated by an upstream OpenAI/OpenRouter HTTP 403 terms-of-service block at 2026-12-27T14:54:04Z. Only the 27 clean pairs completed before the block are scored, they are an early-finishing subset, and Sol's full-82 accuracy is unconfirmed.
- These are same-model, matched, secondary native-product tier results, not an official XLANG leaderboard submission.

## How a matched pair works

![Diagram of a matched pair: one task run twice under the same model, once with Local Operator and once with the peer CLI, on the same VM, tools, caps and judge.](figures/fig0_experiment_design.svg)
**The matched-pair design.** One task, two harnesses, same model, same VM, same desktop tools, same caps and judge. 204 pairs, 408 episodes, four waves.

Four waves: offline-82 on Claude Sonnet 5.5 (82 pairs, 164 episodes), offline-82 on GPT-6.2 Sol (82 pairs, 164 episodes, 27 clean before the upstream 403 block), and the dev20 canary on each model (20 pairs, 40 episodes each).

## Reproducing these numbers

Verify checksums and deterministically regenerate `summary.json` and all 6 vector SVGs into a temporary directory without mutating the repo (zero API keys; reproduced byte-for-byte on Python 3.12 with `matplotlib==3.11.2` and `numpy==2.5.5`):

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

Add `--also-png` for 200-DPI raster inspection copies inside `$out/figures`. The bootstrap (10,000 draws) and permutation (100,000 draws) samplers are seeded from 20261227 and the SVG hash salt is pinned, so two runs are byte-identical.

Gated upstream OSWorld 2.1 task modules and assets remain excluded from this repository; follow [`../../../osworld_v2_adapter/README.md`](../../../osworld_v2_adapter/README.md) and [`../../../../docs/benchmarks/osworld_2/README.md`](../../../../docs/benchmarks/osworld_2/README.md) for licensed Hugging Face retrieval.

<details>
<summary>Full sensitivity matrix (all 9 splits)</summary>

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

</details>

<details>
<summary>Per-wave results tables</summary>

### 2.2 Companion Dual-Model `g35dev20` Canary & Truncated Pre-403 `confirm82g35b1-sol62`

| Wave & Split | `pairs / clusters` | Strict Binary (`exact 1.0`) · Δ (`95% boot CI`; `cPerm p`) | Discordant | Mean Partial · Δ (`95% boot CI`; `cPerm` / `cWilc p`) | Wire Spend · `R` (`95% Fieller CI`) | Cost `cPerm p` / `cWilc p` | Cheaper | USD / Solved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`g35dev20-sonnet55`** (`exposed-20`) | `20 / 20` | **6/20 (30.0%)** vs. 3/20 (15.0%) · **+15.00 pp** `[+0.00, +30.00]` (`0.251 ns`) | `3 / 3 / 0 / 14` | **74.74%** vs. 65.94% · **+8.79 pp** `[+0.96, +17.79]` (`0.067` / `0.151 ns`) | **$14.49** vs. $24.12 · **`0.6007×`** (`-39.9%`) `[0.471, 0.795]` | **`0.00178 **`** / **`0.00422 **`** | **16/20 (80.0%)** | **$2.41** vs. $8.04 (`-70.0%`) |
| **`g35dev20-sol62`** (`exposed-20`) | `20 / 20` | **8/20 (40.0%)** vs. 5/20 (25.0%) · **+15.00 pp** `[-5.00, +35.00]` (`0.375 ns`) | `4 / 4 / 1 / 11` | **82.33%** vs. 66.10% · **+16.23 pp** `[+0.72, +34.17]` (`0.089` / `0.142 ns`) | **$15.71** vs. $17.83 · **`0.8812×`** (`-11.9%`) `[0.633, 1.095]` | `0.258 ns` / `0.154 ns` | **13/20 (65.0%)** | **$1.96** vs. $3.57 (`-44.9%`) |
| *Cross-model `g35dev20`‡ (secondary)* | `40 / 20` | **14/40 (35.0%)** vs. 8/40 (20.0%) · **+15.00 pp** `[+2.50, +30.00]` (`0.108 ns`) | `7 / 7 / 1 / 25` | **78.53%** vs. 66.02% · **+12.51 pp** `[+4.56, +20.79]` (**`0.0085 **`** / **`0.0135 *`**) | **$30.20** vs. $41.95 · **`0.7199×`** (`-28.0%`) `[0.618, 0.838]` | **`0.00107 **`** / **`0.00102 **`** | **29/40 (72.5%)** | **$2.16** vs. $5.24 (`-58.9%`) |
| **`confirm82g35b1-sol62` Pre-403 Clean†** | `27 / 27` | 11/27 (40.7%) vs. 12/27 (44.4%) · −3.70 pp `[-22.22, +14.81]` (`1.000 ns`) | `8 / 3 / 4 / 12` | 65.31% vs. 74.67% · −9.37 pp `[-25.60, +6.46]` (`0.276` / `0.265 ns`) | **$11.77** vs. $16.08 · **`0.7323×`** (`-26.8%`) `[0.614, 0.845]` | **`9.0e-5 ***`** / **`4.3e-4 ***`** | **22/27 (81.5%)** | **$1.07** vs. $1.34 (`-20.1%`) |
| **`confirm82g35b1-sol62` Pre-403 Unexp†** | `21 / 21` | 8/21 (38.1%) vs. 8/21 (38.1%) · +0.00 pp `[-23.81, +23.81]` (`1.000 ns`) | `5 / 3 / 3 / 10` | 61.16% vs. 69.39% · −8.23 pp `[-27.59, +11.62]` (`0.440` / `0.385 ns`) | **$8.70** vs. $12.44 · **`0.6993×`** (`-30.1%`) `[0.551, 0.839]` | **`3.8e-4 ***`** / **`6.1e-4 ***`** | **17/21 (81.0%)** | **$1.09** vs. $1.55 (`-30.1%`) |
| `confirm82g35b1-sol62` All-82 ITT *(incl. 403s)* | `82 / 82` | 12/82 (14.6%) vs. 12/82 (14.6%) · +0.00 pp (`1.000 ns`) | `8 / 4 / 4 / 66` | 26.21% vs. 27.87% · −1.66 pp (`0.676` / `0.681 ns`) | **$16.10** vs. $20.79 · **`0.7743×`** (`-22.6%`) `[0.580, 0.999]` | **`0.0478 *`** / **`0.0112 *`** | `27/82` *(44 tied `$0`)* | **$1.34** vs. $1.73 (`-22.6%`) |

</details>

<details>
<summary>Run identity, pins and CLI parameters</summary>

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

</details>

<details>
<summary>Pinned versions, regressions and incident timeline</summary>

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

</details>

## References

- [Protocol](PROTOCOL.md): pre-registered design, claim gate and analysis plan.
- [Dataset](episodes.jsonl): all 408 sanitized episodes, one JSON record per line.
- [Run identity](run_identity.json): hashes, pins, seeds, windows and receipts.
- [Checksums](SHA256SUMS): SHA-256 for every file in this archive.
- [Summary](summary.json): every statistic quoted here, machine-readable.
