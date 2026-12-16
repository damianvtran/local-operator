# OSWorld 2.1 benchmark results

## Same-model matched confirmation (Gen 7, 82 offline tasks × 3 blocks = 984 episodes, December 2026)

In a pre-registered `K = 3` O'Brien-Fleming matched evaluation on all 82 offline tasks of `osworld-v2.1` (`492` interleaved, 41/41 counterbalanced pairs across three independent blocks; official judge and user-simulator **`anthropic/claude-sonnet-4.6`**), **`local-operator 0.122.22`** (`f207ccc046c3`, after 13 generalizable runtime harness PRs `#4925`–`#5177` and raising the symmetric loopback `wire_meter` cap to `256 MiB`) **significantly reduced both pooled total wire spend and per-task paired spend on both frontier models across every primary and strictly held-out split** — clearing exact 3-stage OBF `K = 3` (`p_raw ≤ 0.04452`) and two-model Bonferroni `×2` (`p_raw ≤ 0.02292` / `p_bonf ≤ 0.04584`) on all 4 primary cost endpoints, while finishing below `1.0×` in **`6/6` independent full-82 blocks** with **`0` `local-operator` wall timeouts** (vs. `7` peer timeouts) and **`0` proxy HTTP 400 cap failures**.

- **Cost reduction (`all-82` ITT, `246` pairs/model):** **`−13.5%`** on **Claude Sonnet 5.5** (`0.865×`, `$230.59` vs. `$266.68`, `cPerm p = 0.0088 **`, `p_bonf = 0.0177 *`; `cWilc p = 4.50e-4 ***`, `p_bonf = 9.00e-4 ***`; `58/82 = 70.7%` tasks cheaper) and **`−32.8%`** on **GPT-6.2 Sol** (`0.672×`, `$129.48` vs. `$192.58`, `cPerm p = 1.00e-5 ***`, `p_bonf = 2.00e-5 ***`; `cWilc p = 5.52e-13 ***`, `p_bonf = 1.10e-12 ***`; **`77/82 = 93.9%` tasks cheaper**). On strictly held-out **`unexposed-62`** (`62` tasks never inspected during development), savings held at **`−11.5%`** on Sonnet (`0.885×`, `cPerm p = 0.0216 *`, `cWilc p = 0.0054 **`) and **`−36.3%`** on Sol (`0.637×`, `cPerm p = 1.00e-5 ***`, `cWilc p = 9.28e-11 ***`, **`60/62 = 96.8%` tasks cheaper**). Across both models (`984` episodes), pooled spend dropped **`−21.6%`** (`0.784×`, `$360.07` vs. `$459.25`, `p = 1.00e-5 ***`) and cost per strict binary pass dropped **`−20.4%`** (`$1.86` vs. `$2.33`).
- **Accuracy & claim-gate honesty:** Mean partial checkpoint scores favored `local-operator` on both models (`+4.22 pp` Sonnet `75.00% vs. 70.78%`, `cPerm p = 0.067 ns`; `+2.12 pp` Sol `73.72% vs. 71.60%`, `cPerm p = 0.341 ns`) and reached `p < 0.0445` under secondary cross-model pooling on `all-scored` (`+3.13 pp`, `cPerm p = 0.030 *`, `cWilc p = 0.037 *`) and strictly held-out `unexposed-62` (`+3.94 pp`, `cPerm p = 0.038 *`). Strict binary completion (`exact 1.0`) finished at statistical parity (`38.2%` vs. `39.0%`, `−0.81 pp`, `p = 0.895 ns` on Sonnet; `40.7%` vs. `41.1%`, `−0.41 pp`, `p = 1.000 ns` on Sol; `unexposed-62` Sol `+1.08 pp`). Accordingly, **neither model individually clears the strict [`PROTOCOL.md §5`](v2.1/matched-offline82/PROTOCOL.md) simultaneous superiority conjunction gate requiring binary lower bound `> 0` AND cost upper bound `< 1`**. All `50,781 / 50,781` priced requests reconcile to OpenRouter `provider_reported_usd` (`max residual = 5.55e-17`; `$819.32` total wire spend; secondary native-product tier — not an official XLANG leaderboard submission).

| Model · comparator | Cohort (`pairs / clusters`) | Strict completion (`exact 1.0`) | Paired binary Δ (`95% cBoot`; unadj. `cPerm p`) | Mean partial Δ (unadj. `cPerm p`) | Total wire spend (`lop` vs. peer) | Pooled spend ratio `R` (`95% cFieller`; unadj. `cPerm p`) | Per-task cost `cWilc p` (`Bonf ×2`) | USD / solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `all-82` ITT (`246 / 82`) | 94/246 (38.2%) vs. 96/246 (39.0%) | −0.81 pp `[-6.50, +5.28]`; `0.895 ns` | **+4.22 pp** (`0.067 ns`) | **$230.59** vs. $266.68 | **`0.865×`** `[0.770,&nbsp;0.965]`; **`0.0088 **`** | **`4.50e-4 ***`** (**`9.00e-4 ***`**) | **$2.45** vs. $2.78 |
| **Claude Sonnet 5.5** · Claude Code `2.1.337` | `unexposed-62` (`186 / 62`) | 77/186 (41.4%) vs. 82/186 (44.1%) | −2.69 pp `[-9.14, +3.76]`; `0.509 ns` | **+4.47 pp** (`0.127 ns`) | **$171.85** vs. $194.13 | **`0.885×`** `[0.797,&nbsp;0.982]`; **`0.0216 *`** | **`0.0054 **`** (**`0.0108 *`**) | **$2.23** vs. $2.37 |
| **GPT-6.2 Sol** · Codex CLI `0.174.0` | `all-82` ITT (`246 / 82`) | 100/246 (40.7%) vs. 101/246 (41.1%) | −0.41 pp `[-4.88, +3.66]`; `1.000 ns` | **+2.12 pp** (`0.341 ns`) | **$129.48** vs. $192.58 | **`0.672×`** `[0.603,&nbsp;0.751]`; **`1.00e-5 ***`** | **`5.52e-13 ***`** (**`1.10e-12 ***`**) | **$1.29** vs. $1.91 |
| **GPT-6.2 Sol** · Codex CLI `0.174.0` | `unexposed-62` (`186 / 62`) | **78/186 (41.9%)** vs. 76/186 (40.9%) | **+1.08 pp** `[-2.69, +4.84]`; `0.793 ns` | **+3.41 pp** (`0.097 ns`) | **$88.95** vs. $139.67 | **`0.637×`** `[0.566,&nbsp;0.728]`; **`1.00e-5 ***`** | **`9.28e-11 ***`** (**`1.86e-10 ***`**) | **$1.14** vs. $1.84 |
| *Cross-model pooled (secondary)* | `all-82` ITT (`492 / 82`) | 194/492 (39.4%) vs. 197/492 (40.0%) | −0.61 pp `[-4.07, +2.85]`; `0.827 ns` | **+3.17 pp** (`0.054 ns`) | **$360.07** vs. $459.25 | **`0.784×`** `[0.715,&nbsp;0.853]`; **`1.00e-5 ***`** | **`3.43e-10 ***`** | **$1.86** vs. $2.33 |
| *Cross-model pooled (secondary)* | `unexposed-62` (`372 / 62`) | 155/372 (41.7%) vs. 158/372 (42.5%) | −0.81 pp `[-4.57, +2.96]`; `0.781 ns` | **+3.94 pp** (**`0.038 *`**) | **$260.80** vs. $333.79 | **`0.781×`** `[0.717,&nbsp;0.850]`; **`1.00e-5 ***`** | **`5.97e-8 ***`** | **$1.68** vs. $2.11 |

Strict completion requires an exact evaluator score of `1.0` (`0.99999` is scored `0`). Stars indicate two-sided unadjusted significance unless labeled `Bonf ×2` (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`, `ns ≥ 0.05`; **all starred cost entries indicate lower `local-operator` spend**, and **all starred accuracy entries indicate higher `local-operator` scores**). Under exact 3-stage OBF `K = 3`, compare raw `p ≤ 0.04452` (unadjusted) or raw `p ≤ 0.02292` / `p_bonf ≤ 0.04584` (Bonferroni `×2`). All 95% intervals and p-values are **task-cluster-robust** (no pseudo-replication across blocks). Separate non-agent costs (`~$99.64` estimated upper-bound EC2 compute at `$0.384/h` `m5.2xlarge` + direct `claude-sonnet-4.6` judge/user-sim calls) are disclosed in the full report.

[Full Gen 7 K=3 report & credential-free replay](v2.1/matched-offline82/README.md) · [Protocol](v2.1/matched-offline82/PROTOCOL.md) · [Sanitized dataset (`episodes.jsonl`)](v2.1/matched-offline82/episodes.jsonl) · [Run identity & pre-registration](v2.1/matched-offline82/run_identity.json) · [Checksums](v2.1/matched-offline82/SHA256SUMS)

![Figure 1 — OSWorld 2.1 Gen 7 K=3 accuracy: Sonnet 5.5 38.2% vs 39.0% (-0.8 pp, p=0.895 ns), GPT-6.2 Sol 40.7% vs 41.1% (-0.4 pp, p=1.000 ns), mean partial +4.2 pp and +2.1 pp, and cohort forest plots with 95% cluster-bootstrap CIs.](v2.1/matched-offline82/figures/fig1_binary_and_partial_paired.svg)
*Strict binary completion, mean partial checkpoint score, cost per solved task, and paired-effect forest plots across cohorts (`95%` task-cluster bootstrap CIs).*

![Figure 2 — Log-log matched-pair wire cost scatter (all 246/246 pairs per model from $0.05): Sonnet R=0.865x (cPerm p=0.0088 **, cWilc p=0.00045 ***, 70.7% tasks cheaper) and Sol R=0.672x (cPerm p=1.0e-5 ***, cWilc p=5.5e-13 ***, 93.9% tasks cheaper; unexposed-62 R=0.637x ***).](v2.1/matched-offline82/figures/fig2_paired_cost_scatter.svg)
*Paired episode wire cost scatter (log-log from `$0.05`, zero clipped pairs) with pooled ratio `R` and unobstructed summary cards.*

![Figure 5 — Cross-study cost ratio progression from Dec 5 pilot (1.43x Sonnet, 2.95x Sol) to archived Gen 1 K=2 (0.90x ns, 0.93x ns) to Gen 7 K=3 (0.86x **, 0.67x *** all-82; 0.89x *, 0.64x *** unexposed-62) and 6/6 independent block reproducibility.](v2.1/matched-offline82/figures/fig5_pilot_to_confirm_and_blocks.svg)
*Cross-study cost-ratio progression across separately archived studies (zero pooling) and `6/6` independent full-82 block reproducibility.*

<details>
<summary>Additional confirmation figures: partial-score waterfalls, termination breakdown, billing components, wall time and request volume</summary>

![Figure 3 — Per-task 3-block mean partial-score delta waterfalls across 82 tasks and termination breakdown across all 984 episodes.](v2.1/matched-offline82/figures/fig3_partial_delta_and_termination.svg)
*Per-task mean paired partial-score waterfalls and episode termination breakdown across all `984` episodes (`0` `lop` wall timeouts vs. `7` peer wall timeouts; `0` failed exits; `0` proxy HTTP 400s).*

![Figure 4 — Exact OpenRouter billing component breakdown, pooled cost ratio Fieller 95% CI forest plot, active wall time, and API request volume.](v2.1/matched-offline82/figures/fig4_cost_composition_and_latency.svg)
*Wire spend by OpenRouter billing component, pooled ratio `R` Fieller 95% CI forest plot, active wall time, and accepted API request / prefix-wipe / `>272k` long-context counts.*

</details>

## Archived prior generations (never pooled across generations)

- **Archived Gen 1 `K = 2` study (`local-operator 0.118.13`, `c238861842`, 656 episodes, Dec 6, 2026):** Preserved verbatim with immutable checksums at [`v2.1/matched-offline82-gen1-v0.118.13/`](v2.1/matched-offline82-gen1-v0.118.13/README.md) (to re-run its verification snippet from the repo root, set `kit=benchmarks/osworld_2_1/v2.1/matched-offline82-gen1-v0.118.13`; its `README.md` is preserved byte-for-byte with untouched `SHA256SUMS`; `Sonnet 5.5` `+6.71 pp` binary `p = 0.069 ns`, `R = 0.902×` `cPerm p = 0.155 ns` / `cWilc p = 0.0045 **`; `GPT-6.2 Sol` `+5.49 pp` binary `p = 0.092 ns`, `+4.03 pp` partial `cWilc p = 0.013 *`, `R = 0.928×` `cPerm p = 0.403 ns` / `cWilc p = 2.24e-5 ***`; `11` competitor HTTP 400s under the earlier 64 MiB proxy cap).
- **Closed intermediate generations (`Gen 2–5` Look-1 futility stops; `Gen 6` & `Gen 8` `exposed-20`-only dev gates):** Documented with pre-registration digests and aggregate outcomes in [`v2.1/matched-offline82/README.md#5-closed-prior-generations-study-ledger-zero-cross-generation-pooling`](v2.1/matched-offline82/README.md#5-closed-prior-generations-study-ledger-zero-cross-generation-pooling). `unexposed-62` remained 100% blinded across every intermediate generation.
- **Historical exploratory pilot (`local-operator v0.118.0 + #4825`, 20 tasks, Dec 5, 2026):** Prior to runtime harness optimizations, the 20-task pilot ran at `1.43×` on Sonnet (`$31.37` vs. `$21.95`, `3/20` vs. `2/20`) and `2.95×` on Sol (`$48.77` vs. `$16.54`, `7/20` vs. `6/20`), archived alongside its 16-task [PR #4826](https://github.com/damianvtran/local-operator/pull/4826) cache ablation:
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
- [Automation pipeline benchmark](../automation_pipeline/README.md), a separate paired warm-catalog workload (`0.4864×` cost ratio vs. Claude Code from archived `v0.117.5` / `0ae01e82fe66` receipts; offline `--reverify` validates receipt checksum/replay integrity without live re-execution). Its measured cost savings reflect a different workload shape than multi-turn desktop execution.
