# OSWorld 2.1 benchmark results

## Same-model matched confirmation (82 offline tasks × 2 blocks = 656 episodes, December 2026)

In a pre-registered `K = 2` O'Brien-Fleming matched evaluation on all 82 offline tasks of `osworld-v2.1` (`328` interleaved, 41/41 counterbalanced pairs across two independent blocks; official judge and user-simulator **`anthropic/claude-sonnet-4.6`**), **`local-operator 0.118.13`** (`c238861842`, after 9 generalizable runtime harness optimization PRs plus `#4859` billing parity gate and `#4853` docs) **finished ahead of both first-party CLIs on strict binary completion in 4/4 independent full-82 blocks and reduced per-task paired wire spend significantly on both models** (`cWilc p_raw = 0.0045 **`, `p_bonf = 0.0091` on Sonnet 5.5; `p_raw = 2.24e-5 ***`, `p_bonf = 4.49e-5` on GPT-6.2 Sol — both surviving OBF `K = 2` and two-model Bonferroni `×2`, i.e., `p_raw < 0.0240` / `p_bonf < 0.0480`).

On the **strictly held-out `unexposed-62` split** (62 tasks never inspected during harness development), **GPT-6.2 Sol beat Codex CLI simultaneously on pooled cost (`0.783×`, `−21.7%`, unadj. `p = 2.00e-5 ***`, `p_bonf = 4.00e-5 < 0.0480`), mean partial score (`+5.67 pp`, unadj. `cWilc p = 0.0038 **`, `p_bonf = 0.0077 < 0.0480`), and unadjusted strict binary completion (`+7.26 pp`, unadj. `cPerm p = 0.047 * < 0.0480`; `p_bonf = 0.094 ns`, not surviving Bonferroni `×2`)**. On full `all-82` ITT, **neither model individually clears the strict [`PROTOCOL.md §5`](v2.1/matched-offline82/PROTOCOL.md) simultaneous superiority conjunction gate under Bonferroni `×2`**: pooled-sum cost ratio point estimates favor `local-operator` (`0.902×` Sonnet, `0.928×` Sol), while their 95% Fieller CIs include `1.0` due to retained right-tail episodes (`$563.71` total agent wire spend across `34,198 / 34,198` `provider_reported` requests, `0` unpriced accepted calls). Both pairs used the same model, budgets (`3600 s`, `$8.00`), reasoning effort (`high`), pinned `desktop_mcp` server, and metered OpenRouter route; each harness retained its native tools (secondary native-product tier — not an official XLANG leaderboard submission).

| Model · comparator | Cohort (`pairs / clusters`) | Strict completion (`exact 1.0`) | Paired binary Δ (`95% cBoot`; unadj. `cPerm p`) | Mean partial Δ (unadj. `cWilc p`) | Total wire spend (`lop` vs. peer) | Pooled spend ratio `R` (`95% cFieller`; unadj. `cPerm p`) | Per-task cost `cWilc p` (`Bonf ×2`) | USD / solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `all-82` ITT (`164 / 82`) | **68/164 (41.5%)** vs. 57/164 (34.8%) | **+6.71 pp** `[+0.61, +13.41]`; `p = 0.069 ns` | **+4.00 pp** (`0.313 ns`) | **$156.27** vs. $173.22 | **0.902×** `[0.763,&nbsp;1.038]`; `0.155 ns` | **`0.0045 **`** (`0.0091 **`) | **$2.30** vs. $3.04 |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `unexposed-62` (`124 / 62`) | **58/124 (46.8%)** vs. 51/124 (41.1%) | **+5.65 pp** `[−0.81, +13.71]`; `p = 0.197 ns` | **+4.36 pp** (`0.469 ns`) | **$117.33** vs. $121.50 | **0.966×** `[0.788,&nbsp;1.134]`; `0.690 ns` | `0.078 ns` (`0.157 ns`) | **$2.02** vs. $2.38 |
| **GPT-6.2 Sol** · Codex CLI `0.174.0` | `all-82` ITT (`164 / 82`) | **68/164 (41.5%)** vs. 59/164 (36.0%) | **+5.49 pp** `[+0.00, +11.59]`; `p = 0.092 ns` | **+4.03 pp** (**`0.013 *`**) | **$112.75** vs. $121.48 | **0.928×** `[0.775,&nbsp;1.099]`; `0.403 ns` | **`2.24e-5 ***`** (`4.49e-5 ***`) | **$1.66** vs. $2.06 |
| **GPT-6.2 Sol** · Codex CLI `0.174.0` | `unexposed-62` (`124 / 62`) | **53/124 (42.7%)** vs. 44/124 (35.5%) | **+7.26 pp** `[+1.61, +13.71]`; **`p = 0.047 *`** | **+5.67 pp** (**`0.0038 **`**) | **$70.43** vs. $89.90 | **0.783×** `[0.714,&nbsp;0.870]`; **`2.00e-5 ***`** | **`9.55e-7 ***`** (`1.91e-6 ***`) | **$1.33** vs. $2.04 |
| *Cross-model pooled (secondary, non-prereg.)* | `all-82` ITT (`328 / 82`) | **136/328 (41.5%)** vs. 116/328 (35.4%) | **+6.10 pp** `[+1.52, +11.28]`; **`p = 0.021 *`** | **+4.02 pp** (**`0.0095 **`**) | **$269.02** vs. $294.69 | **0.913×** `[0.805,&nbsp;1.021]`; `0.115 ns` | **`3.40e-4 ***`** | **$1.98** vs. $2.54 |

Strict completion requires an exact evaluator score of `1.0` (`0.99999` is scored `0`). Stars indicate two-sided unadjusted significance unless labeled `Bonf ×2` (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`, `ns ≥ 0.05`; **all starred cost entries indicate lower `local-operator` spend**, and **all starred accuracy entries indicate higher `local-operator` scores**). Under OBF `K = 2`, compare raw `p < 0.0480` (unadjusted) or raw `p < 0.0240` / `p_bonf < 0.0480` (Bonferroni `×2`). All 95% intervals and p-values are **task-cluster-robust** (no pseudo-replication across blocks). On `all-82` ITT, `local-operator` was cheaper on **`99/164` (60.4%)** Sonnet pairs and **`119/164` (72.6%)** Sol pairs (`218/328 = 66.5%` overall), with `0` HTTP 400 rejections across `16,831` `local-operator` calls vs. `11` on comparators (all `11` rejected locally before upstream dispatch by the `wire_meter` 64 MiB request-body cap; excluding those 6 pairs is reported in the full report). Separate non-agent costs (`~$68.80` upper-bound AWS EC2 `m5.2xlarge` compute + direct OpenRouter `claude-sonnet-4.6` judge/user-sim calls) and the `8/656` upstream evaluator exceptions (`task_025`, `task_040`; Manski bounds stay strictly positive) are disclosed in full in the report.

[Full K=2 confirmation report & credential-free replay](v2.1/matched-offline82/README.md) · [Protocol](v2.1/matched-offline82/PROTOCOL.md) · [Sanitized dataset (`episodes.jsonl`)](v2.1/matched-offline82/episodes.jsonl) · [Run identity & pre-registration](v2.1/matched-offline82/run_identity.json) · [Checksums](v2.1/matched-offline82/SHA256SUMS)

![Figure 1 — OSWorld 2.1 K=2 accuracy: Sonnet 5.5 41.5% vs 34.8% (+6.71 pp, cPerm p=0.069 ns), GPT-6.2 Sol 41.5% vs 36.0% (+5.49 pp, p=0.092 ns), mean partial +4.00 pp and +4.03 pp (cWilc p=0.013 *), and cohort forest plots with 95% cluster-bootstrap CIs.](v2.1/matched-offline82/figures/fig1_binary_and_partial_paired.svg)
*Strict binary completion, mean partial checkpoint score, cost per solved task, and paired-effect forest plots across cohorts (`95%` task-cluster bootstrap CIs).*

![Figure 2 — Log-log matched-pair wire cost scatter (all 164/164 pairs per model from $0.05): Sonnet R=0.902x (cWilc p=0.0045 **, Bonf 0.0091 **, 60.4% cheaper) and Sol R=0.928x (cWilc p=2.24e-5 ***, Bonf 4.49e-5 ***, 72.6% cheaper; unexposed-62 R=0.783x ***).](v2.1/matched-offline82/figures/fig2_paired_cost_scatter.svg)
*Paired episode wire cost scatter (log-log from `$0.05`, zero clipped pairs) with equal-cost diagonal, pooled ratio `R`, and unobstructed summary cards.*

![Figure 5 — Before/after cost ratio progression from Dec 5 pilot (1.43x Sonnet, 2.95x Sol) to Dec 6 K=2 confirmation (0.75x Exp-20 / 0.90x All-82 Sonnet; 0.78x Unexp-62 / 0.93x All-82 Sol) and 4/4 independent full-82 block binary leads.](v2.1/matched-offline82/figures/fig5_pilot_to_confirm_and_blocks.svg)
*Sequential pilot-to-confirmation cost-ratio progression (`paired bootstrap` vs. `Fieller` 95% CIs) and `4/4` independent full-82 block reproducibility.*

<details>
<summary>Additional confirmation figures: partial-score waterfalls, termination breakdown, billing components, wall time and request volume</summary>

![Figure 3 — Per-task 2-block mean partial-score delta waterfalls across 82 tasks and termination breakdown across all 656 episodes.](v2.1/matched-offline82/figures/fig3_partial_delta_and_termination.svg)
*Per-task mean paired partial-score waterfalls and episode termination breakdown across all `656` episodes (`9` non-cap failed exits: `6` competitor proxy 64 MiB HTTP 400s + `3` `lop` `task_048`).*

![Figure 4 — Exact OpenRouter billing component breakdown, pooled cost ratio Fieller 95% CI forest plot, active wall time, and API request volume.](v2.1/matched-offline82/figures/fig4_cost_composition_and_latency.svg)
*Wire spend by OpenRouter billing component, pooled ratio `R` Fieller 95% CI forest plot, active wall time, and API request / HTTP 400 / prefix-wipe counts.*

</details>

## Historical exploratory pilot (20 tasks, December 5, 2026)

Prior to the 9 runtime harness optimization PRs (`#4861`–`#4892`, plus `#4859` billing parity gate and `#4853` docs), the exploratory 20-task pilot (`local-operator v0.118.0 + #4825`, `max_usd = $6.00`, `verifier_rounds = 2`, `gpt-4o`/`gpt-4.1` judge) completed one more task on each model (`3/20` vs. `2/20` Sonnet 5.5; `7/20` vs. `6/20` GPT-6.2 Sol; exact McNemar `p = 1.000`) while spending **more** in both comparisons (**`1.43×`** `[1.09, 1.77]` on Sonnet, `$31.37` vs. `$21.95`, Wilcoxon `p = 0.0042 **`; **`2.95×`** `[2.27, 3.82]` on Sol, `$48.77` vs. `$16.54`, `p < 0.0001 ***`). It remains archived alongside its controlled 16-task [PR #4826](https://github.com/damianvtran/local-operator/pull/4826) cache ablation (prefix wipes cut `87 → 25` on Sonnet and `104 → 37` on Sol):

[Archived 20-task pilot report & replay](v2.1/matched-offline20/README.md) · [Frozen exposed-20 cohort](offline20-v21-candidate.json) · [Pilot checksums](v2.1/matched-offline20/SHA256SUMS)

## Separate descriptive baseline (82 offline tasks)

Three earlier Local Operator configurations each scored all 82 task IDs. These are **not same-model comparisons**. Recorded model-cost estimates for Kimi and DeepSeek each omit one missing usage receipt and should not be interpreted as complete invoices or compared against the matched wire totals above.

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
- [Automation pipeline benchmark](../automation_pipeline/README.md), a separate paired warm-catalog workload (`0.4864×` cost ratio vs. Claude Code from archived `v0.117.5` / `0ae01e82fe66` receipts; offline `--reverify` validates receipt checksum/replay integrity without live re-execution on `c238861842`). Its measured cost savings reflect a different workload shape than multi-turn desktop execution.
