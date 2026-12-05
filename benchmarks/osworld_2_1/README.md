# OSWorld 2.1 benchmark results

## Same-model matched pilot (20 tasks, December 2026)

Local Operator completed one more task on each model, but **the accuracy difference was inconclusive and Local Operator spent more in both comparisons**. These are exploratory paired results on a frozen stratified sample of the `osworld-v2.1` offline split, not a leaderboard submission or full-split confirmation. Both pairs used the same model and metered OpenRouter route; each harness retained its native tools.

| Model · comparator | Strict completion (Local Operator vs. comparator) | Paired completion difference (95% CI; exact McNemar p) | Total wire spend (Local Operator vs. comparator) | Spend ratio (95% CI) |
| :--- | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5 · Claude Code 2.1.337 | 3/20 vs. 2/20 | +5 pp [−15, +25]; p = 1.000 | $31.37 vs. $21.95 | 1.43× [1.09,&nbsp;1.77] |
| GPT-6.2 Sol · Codex CLI 0.174.0 | 7/20 vs. 6/20 | +5 pp [−10, +20]; p = 1.000 | $48.77 vs. $16.54 | 2.95× [2.27,&nbsp;3.82] |

Strict completion requires an evaluator score of exactly `1.0`. The paired task-bootstrap confidence intervals for the completion difference and pooled spend ratio reflect variation across tasks, not repeat-run variability. Neither pair met the [preregistered joint accuracy-and-cost gate](v2.1/matched-offline82/PROTOCOL.md#pilot-and-confirmatory-analysis).

The exploratory, unadjusted exact Wilcoxon tests on paired task costs in USD gave p = 0.0042 (\*\*) for Sonnet and p < 0.0001 (\*\*\*) for Sol. The stars indicate **higher Local Operator spend** (\*\* p < 0.01; \*\*\* p < 0.001) and apply to the paired USD tests, not the pooled ratios.

[Full pilot report and credential-free replay](v2.1/matched-offline20/README.md) · [Frozen task cohort](offline20-v21-candidate.json) · [Checksums](v2.1/matched-offline20/SHA256SUMS) · [82-task confirmation protocol (pending)](v2.1/matched-offline82/PROTOCOL.md)

![Same-model accuracy: strict completion and mean partial scores with 95% intervals; cost per solved task annotated on the completion bars.](v2.1/matched-offline20/figures/fig1_binary_and_partial_paired.svg)

![Same-model wire spend per paired task with an equal-cost reference line and pooled cost ratios.](v2.1/matched-offline20/figures/fig2_paired_cost_scatter.svg)

### Cache ablation (16 deterministic tasks)

The [ablation](v2.1/matched-offline20/README.md#31-controlled-16-task-deterministic-pr-4826-ablation-post-4826-vs-pre-4826) for [PR #4826](https://github.com/damianvtran/local-operator/pull/4826) observed fewer mid-episode prefix-cache wipes after enabling image compression and raising the stale-image flush threshold: **87 → 25** on Sonnet 5.5 and **104 → 37** on Sol. On this subset, observed total wire spend fell **26.8%** on Sonnet and rose **9.0%** on Sol; both spend-ratio intervals include 1. This before/after comparison within Local Operator is separate from the 20-task pilot and does not establish a general spend reduction.

![PR #4826 ablation: mid-episode prefix-cache wipes and spend before and after the change on 16 non-judge tasks.](v2.1/matched-offline20/figures/fig5_pr4826_cache_ablation.svg)

<details>
<summary>Additional pilot figures: partial scores, terminations, cost breakdown and latency</summary>

![Per-task paired partial-score differences annotated with termination reasons.](v2.1/matched-offline20/figures/fig3_partial_delta_and_termination.svg)

![Wire spend by billing component, wall time and request volume.](v2.1/matched-offline20/figures/fig4_cost_composition_and_latency.svg)

</details>

## Separate descriptive baseline (82 offline tasks)

Three Local Operator configurations each scored all 82 task IDs. These are **not same-model comparisons**. Recorded model-cost estimates for Kimi and DeepSeek each omit one missing usage receipt and should not be interpreted as complete invoices or compared against the pilot's wire totals.

| Model | Strict completion | Mean partial | Recorded model-cost estimate |
| :--- | ---: | ---: | ---: |
| Kimi K3.1 Pro | 31/82 (37.80%) | 68.19% | $234.44 |
| DeepSeek V4.1 Flash 1017 | 26/82 (31.71%) | 64.19% | $18.62 |
| MuseSpark 1.3 | 26/82 (31.71%) | 61.90% | $243.35 |

[Descriptive report with split-disclosed external references](RESULTS_V21_OFFLINE82_2026_12.md) · [Scored rows and reference snapshot](results_v21_offline82_2026_12.json)

![Recorded model cost and strict binary accuracy for the three descriptive offline-82 Local Operator configurations.](figures/osworld21-pareto-cost-accuracy.svg)

## Apparatus and related benchmarks

- [OSWorld methods and historical 2.0 runs](../../docs/benchmarks/osworld_2/README.md) and [2.1 campaign pin table](../../docs/benchmarks/osworld_2/TAKEOVER_V21_2026_10_25.md#1-release-population-and-frozen-diagnostic-cohort).
- [Runnable OSWorld adapter package](../osworld_v2_adapter/README.md): the checked-in default manifest pins 2.0 (`osworld-v2-2026.08.08`); the runner also supports explicit 2.1 pins. The adapter is separate from this results and replay kit.
- [Automation pipeline benchmark](../automation_pipeline/README.md), a separate paired warm-catalog workload. Its measured cost savings do not establish OSWorld savings.
