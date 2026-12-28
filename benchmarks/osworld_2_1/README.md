# OSWorld 2.1 benchmark results

Local Operator and the first-party CLI for the same model were run on the same OSWorld 2.1 tasks, on the same VM image, with the same desktop tools and the same judge. Across 408 episodes in four waves, Local Operator spent 30.0% less on model calls on the primary 82-task pairs and scored ahead, though the 82-pair accuracy difference is not statistically significant. On the 20-task dual-model canary, pooled across both models (40 pairs), it was both significantly more accurate (+12.5 pp mean partial score, p = 0.0085) and significantly cheaper (−28.0% wire cost, p = 0.0011).

![Bar charts comparing Local Operator 0.134.10 with Claude Code 2.1.337 and Codex CLI 0.174.0 on OSWorld 2.1: mean partial score and wire cost per task, on the dual-model canary and on the primary offline-82 pairs, with 95% confidence intervals and significance brackets.](v2.1/matched-offline82/figures/fig1_headline_bars.svg)
**Figure 1. Better and cheaper.** Top row: the dual-model canary, 40 matched pairs on 20 tasks (accuracy +12.5 pp, p = 0.0085; wire cost −28.0%, p = 0.0011). Bottom row: the primary offline-82 pairs, Claude Sonnet 5.5 vs Claude Code 2.1.337 (wire cost −30.0%, p = 1.0e-5; wall time −22.7%, p = 0.0086; cost per solved task −32.1%; accuracy ahead, not significant, p = 0.421). Whiskers are 95% confidence intervals of each arm's mean; brackets carry the two-sided paired permutation p-value.

### The short version

- **Cheaper on the primary pairs.** 30.0% less wire cost (p = 1.0e-5) and 22.7% less wall time (p = 0.0086) across 82 matched tasks.
- **Accuracy ahead, not significant.** Mean partial score 72.7% vs 69.8% (+2.9 pp, p = 0.421) and strict completion 39.0% vs 37.8%: ahead, not significant at 82 pairs.
- **Both at once.** Pooled across both models, the 40-pair dual-model canary is 12.5 pp more accurate (p = 0.0085) and 28.0% cheaper (p = 0.0011).
- **Cheaper per solved task.** $1.85 vs $2.73 (−32.1%) on the primary pairs; $2.16 vs $5.24 (−58.9%) on the dual-model canary.
- **Held out.** On 62 tasks never inspected during development, cost fell 27.0% (p = 0.0017). Mean partial score was ahead, not significant (+2.5 pp, p = 0.589); strict binary was 40.3% vs 41.9%.

### Headline results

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

### Why it is cheaper

All four OpenRouter billing components are lower on offline-82 (Claude Sonnet 5.5): cache read −44.6% ($20.43 vs $36.90), 5-minute cache write −24.1% ($17.00 vs $22.40), output and thinking −13.7% ($21.80 vs $25.26), and fresh input −39.8% ($0.016 vs $0.027). Local Operator also made 12.3% fewer accepted requests (3,708 vs 4,227) and hit zero wall-time timeouts across its 204 episodes, against 3 for the peer. The mechanism: a smaller live context, evidence verification against the warm prompt cache instead of cold verifier calls, and a local preflight that keeps avoidable work off the wire.

### What we do not claim

- The offline-82 accuracy difference is not statistically significant (+1.2 pp strict, p = 1.000; +2.9 pp partial, p = 0.421). No significant loss is not equivalence.
- The strict PROTOCOL.md §5 conjunction gate (binary lower bound above zero and cost upper bound below one on offline-82) is not claimed. One block (K = 1) was run.
- The pooled dual-model canary is a secondary analysis on the exposed-20 dev tasks (20 clusters, 40 pairs). It is never pooled with offline-82 and is not the pre-registered primary endpoint.
- The GPT-6.2 Sol offline-82 wave was truncated by an upstream OpenAI/OpenRouter HTTP 403 terms-of-service block at 2026-12-27T14:54:04Z. Only the 27 clean pairs completed before the block are scored, they are an early-finishing subset, and Sol's full-82 accuracy is unconfirmed.

The full list, with the claim-gate detail, is in the [full report](v2.1/matched-offline82/README.md#what-we-do-not-claim).

[Full report](v2.1/matched-offline82/README.md) · [Protocol](v2.1/matched-offline82/PROTOCOL.md) · [Dataset](v2.1/matched-offline82/episodes.jsonl) · [Run identity](v2.1/matched-offline82/run_identity.json) · [Checksums](v2.1/matched-offline82/SHA256SUMS)

<details>
<summary>Supporting figures</summary>

![Paired cost × performance trajectories from each peer CLI to Local Operator for strict binary completion (A) and mean partial score (B); up and to the left is better.](v2.1/matched-offline82/figures/fig2_cost_vs_performance_frontier.svg)
**Figure 2. Cost × performance.** Each arrow moves one cohort from the peer harness (open circle) to Local Operator (filled circle) on identical tasks: lower cost, equal or higher score, in every plotted cohort.

![Forest plot of pooled wire-spend ratios with 95% Fieller intervals across eight cohorts (A), and wire spend per strictly solved task across five cohorts (B).](v2.1/matched-offline82/figures/fig3_spend_ratio_and_cost_per_pass.svg)
**Figure 3. Spend ratios.** Panel A: pooled spend ratio R (Local Operator ÷ peer) with 95% Fieller intervals; R < 1 means Local Operator spent less. Panel B: wire spend per strict binary pass.

![Paired episode cost scatter, OpenRouter billing components for every arm, and the offline-82 efficiency profile.](v2.1/matched-offline82/figures/fig4_paired_cost_and_efficiency.svg)
**Figure 4. Where the money went.** Paired per-episode cost (A, B), the OpenRouter billing components (C; fresh input is the thin unlabelled band at the end of each bar), and the offline-82 efficiency profile against Claude Code 2.1.337 (D).

![Paired strict-binary and mean-partial delta forest plots across eight cohorts, a per-task partial-score count summary, and the 408-episode execution audit.](v2.1/matched-offline82/figures/fig5_accuracy_cohorts_and_waterfalls.svg)
**Figure 5. Accuracy and execution audit.** Paired accuracy deltas per cohort (A, B), per-task partial-score outcomes on offline-82 (C), and the status of all 408 episodes (D).

</details>

<details>
<summary>The matched-pair design</summary>

![Diagram of a matched pair: one task run twice under the same model, once with Local Operator and once with the peer CLI, on the same VM, tools, caps and judge.](v2.1/matched-offline82/figures/fig0_experiment_design.svg)
**The matched-pair design.** One task, two harnesses, same model, same VM, same desktop tools, same caps and judge. 204 pairs, 408 episodes, four waves.

</details>

<details>
<summary>Full results matrix, all 9 splits</summary>

| Model · comparator | Split / Cohort (`pairs / clusters`) | Strict binary (`exact 1.0`) · Δ (`cPerm p`) | Mean partial · Δ (`cPerm p` / `cWilc p`) | Wire spend (`lop` vs. peer) | Pooled ratio `R` (`95% Fieller CI`) | Cost `cPerm p` / `cWilc p` | Cheaper | USD / solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | **`offline-82` ITT** (`82 / 82`) | **32/82 (39.0%)** vs. 31/82 (37.8%) · **+1.22 pp** (`1.000 ns`) | **72.68%** vs. 69.79% · **+2.89 pp** (`0.421` / `0.726 ns`) | **$59.25** vs. $84.59 | **`0.7005×`** (`-30.0%`) `[0.615, 0.816]` | **`1.0e-5 ***`** / **`2.2e-5 ***`** | **60/82 (73.2%)** | **$1.85** vs. $2.73 (`-32.1%`) |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `offline-82` Scored (`80 / 80`) | **32/80 (40.0%)** vs. 31/80 (38.8%) · **+1.25 pp** (`1.000 ns`) | **73.52%** vs. 71.53% · **+1.99 pp** (`0.579` / `0.894 ns`) | **$58.18** vs. $83.28 | **`0.6986×`** (`-30.1%`) `[0.612, 0.816]` | **`3.0e-5 ***`** / **`3.3e-5 ***`** | **58/80 (72.5%)** | **$1.82** vs. $2.69 (`-32.3%`) |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | **`unexposed-62` ITT** (`62 / 62`) | 25/62 (40.3%) vs. 26/62 (41.9%) · −1.61 pp (`1.000 ns`) | **71.58%** vs. 69.13% · **+2.46 pp** (`0.589` / `0.708 ns`) | **$44.05** vs. $60.36 | **`0.7297×`** (`-27.0%`) `[0.622, 0.891]` | **`0.00175 **`** / **`0.00098 ***`** | **44/62 (71.0%)** | **$1.76** vs. $2.32 (`-24.1%`) |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `exposed-20` in B1 (`20 / 20`) | **7/20 (35.0%)** vs. 5/20 (25.0%) · **+10.00 pp** (`0.625 ns`) | **76.08%** vs. 71.83% · **+4.25 pp** (`0.319` / `0.969 ns`) | **$15.20** vs. $24.22 | **`0.6276×`** (`-37.2%`) `[0.503, 0.830]` | **`0.00290 **`** / **`0.00422 **`** | **16/20 (80.0%)** | **$2.17** vs. $4.84 (`-55.2%`) |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `dev20` Canary (`20 / 20`) | **6/20 (30.0%)** vs. 3/20 (15.0%) · **+15.00 pp** (`0.251 ns`) | **74.74%** vs. 65.94% · **+8.79 pp** (`0.067` / `0.151 ns`) | **$14.49** vs. $24.12 | **`0.6007×`** (`-39.9%`) `[0.471, 0.795]` | **`0.00178 **`** / **`0.00422 **`** | **16/20 (80.0%)** | **$2.41** vs. $8.04 (`-70.0%`) |
| **GPT-6.2 Sol** · Codex CLI `0.174.0` | `dev20` Canary (`20 / 20`) | **8/20 (40.0%)** vs. 5/20 (25.0%) · **+15.00 pp** (`0.375 ns`) | **82.33%** vs. 66.10% · **+16.23 pp** (`0.089` / `0.142 ns`) | **$15.71** vs. $17.83 | **`0.8812×`** (`-11.9%`) `[0.633, 1.095]` | `0.258 ns` / `0.154 ns` | **13/20 (65.0%)** | **$1.96** vs. $3.57 (`-44.9%`) |
| *Cross-model `dev20`‡ (secondary)* | `dev20` Pooled (`40 / 20`) | **14/40 (35.0%)** vs. 8/40 (20.0%) · **+15.00 pp** (`0.108 ns`) | **78.53%** vs. 66.02% · **+12.51 pp** (**`0.0085 **`** / **`0.0135 *`**) | **$30.20** vs. $41.95 | **`0.7199×`** (`-28.0%`) `[0.618, 0.838]` | **`0.00107 **`** / **`0.00102 **`** | **29/40 (72.5%)** | **$2.16** vs. $5.24 (`-58.9%`) |
| **GPT-6.2 Sol** · Codex CLI `0.174.0`† | Pre-403 Clean (`27 / 27`)† | 11/27 (40.7%) vs. 12/27 (44.4%) · −3.70 pp (`1.000 ns`) | 65.31% vs. 74.67% · −9.37 pp (`0.276` / `0.265 ns`) | **$11.77** vs. $16.08 | **`0.7323×`** (`-26.8%`) `[0.614, 0.845]` | **`9.0e-5 ***`** / **`4.3e-4 ***`** | **22/27 (81.5%)** | **$1.07** vs. $1.34 (`-20.1%`) |
| **GPT-6.2 Sol** · Codex CLI `0.174.0`† | Pre-403 Unexposed (`21 / 21`)† | 8/21 (38.1%) vs. 8/21 (38.1%) · +0.00 pp (`1.000 ns`) | 61.16% vs. 69.39% · −8.23 pp (`0.440` / `0.385 ns`) | **$8.70** vs. $12.44 | **`0.6993×`** (`-30.1%`) `[0.551, 0.839]` | **`3.8e-4 ***`** / **`6.1e-4 ***`** | **17/21 (81.0%)** | **$1.09** vs. $1.55 (`-30.1%`) |

Strict completion requires an exact evaluator score of `1.0` (`0.99999` is scored `0`). Stars indicate two-sided unadjusted significance (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`, `ns ≥ 0.05`; all starred cost entries indicate lower `local-operator` spend, and all starred accuracy entries indicate higher `local-operator` scores). †Pre-403 Sol subsets come from `confirm82g35b1-sol62` prior to the `2026-12-27T14:54:04Z` upstream OpenAI/OpenRouter HTTP 403 ToS block and are an early-finishing truncated subset. ‡Secondary cross-model `dev20` pooling is on the `exposed-20` cohort only (`20` unique task clusters) and is never pooled with `offline-82`.

</details>

<details>
<summary>Run metadata and pins</summary>

Every software pin, binary digest, upstream benchmark commit, AWS guest parameter, hyperparameter, PRNG seed, rate card, incident timestamp, and AWS zero-instance teardown receipt is archived in [`run_identity.json`](v2.1/matched-offline82/run_identity.json) and checksummed in [`SHA256SUMS`](v2.1/matched-offline82/SHA256SUMS):

| Parameter | Exact Value |
| :--- | :--- |
| **`local-operator` build** | `0.134.10` · commit `3ebe46ae7fe2a38cc70ddb45406a7583c09efb64` · wheel `local_operator-0.134.10-py3-none-any.whl` (`sha256: ef474f48...`) |
| **Comparator builds** | Claude Code `2.1.337` (`sha256: e102f575...`, `-p --strict-mcp-config --permission-mode bypassPermissions --no-session-persistence`) · Codex CLI `0.174.0` (`sha256: 76115c50...`, `exec --strict-config --dangerously-bypass-approvals-and-sandbox --ephemeral --skip-git-repo-check`) |
| **Benchmark & manifests** | `osworld-v2.1` (`xlang-ai/OSWorld-V2` commit `3d778a3c...`) · offline-82 manifest `a14975fe...` · task hashes `c54d4283...` · exposed-20 `383e125d...` · pre-registration `f1be5685...` |
| **Guest VM & budgets** | AWS `us-east-1`, AMI `ami-01017272139e01feb`, `m5.2xlarge`, `120 GB` gp3, `1920×1080`, `wall_s = 3600`, `max_usd = $8.00`, `reasoning_effort = high`, `tool_surface_mode = stock`, symmetric `256 MiB` loopback `wire_meter` proxy |
| **Gen 35 runtime flags** | `--completion-verification auto --verifier-rounds 0 --warm-audit-rounds 0 --verifier-max-commands 5 --verifier-wall-s 135 --verifier-reasoning-effort adaptive --no-verifier-challenge-on-inconclusive --compaction-threshold-tokens 0` |
| **Official judge & user-sim** | `anthropic/claude-sonnet-4.6` via `https://openrouter.ai/api/v1` (identical across all arms; `17` judge tasks, `5` user-sim tasks) |
| **Execution window & billing** | `2026-12-27T10:37:00Z .. 2026-12-27T18:18:13Z` · `$252.87` total agent wire USD (`15,406/15,406` priced calls — `15,405` accepted HTTP 200 + `1` drained wall-timeout call — reconciled to `1.11e-16`) · `~$37.25` separate EC2 compute upper bound · AWS teardown verified `[]` at `2026-12-27T18:25:35Z` |

</details>

## Apparatus and related benchmarks

- [OSWorld methods and apparatus](../../docs/benchmarks/osworld_2/README.md) and [2.1 campaign pin table](../../docs/benchmarks/osworld_2/TAKEOVER_V21_2026_10_25.md#1-release-population-and-frozen-diagnostic-cohort).
- [Runnable OSWorld adapter package](../osworld_v2_adapter/README.md): shared runnable package separate from this checksummed results and replay kit.
- [Automation pipeline benchmark](../automation_pipeline/README.md): separate 36-record warm-catalog workload (`0.4864×` cost ratio vs. Claude Code from archived `v0.117.5` receipts).
