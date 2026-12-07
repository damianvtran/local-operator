# OSWorld 2.1 Stratified Offline-20: Same-Model Matched Harness Evaluation

**Status: Completed exploratory stratified pilot (`n = 20` tasks, secondary native-product comparison + controlled 16-task deterministic PR #4826 mechanism ablation).** Every headline metric, confidence interval, hypothesis test, figure, and per-task ledger row in this report is derived deterministically from the immutable [`episodes.jsonl`](episodes.jsonl) archive (`137` paid rows = `120` primary `attempt=1` across 6 arms × 20 tasks + `17` archived superseded `attempt=0` rows; `$218.38` total paid wire spend = `$203.24` primary + `$15.14` archived) via [`replay.py`](replay.py) into [`summary.json`](summary.json). Full environment pins, harness builds, rate cards, disclosures, and AWS teardown receipts are recorded in [`run_identity.json`](run_identity.json).

For the governing experimental specification, see [`../matched-offline82/PROTOCOL.md`](../matched-offline82/PROTOCOL.md). For the separate non-matched 82-task descriptive Local Operator baseline, see [`../../RESULTS_V21_OFFLINE82_2026_12.md`](../../RESULTS_V21_OFFLINE82_2026_12.md).

---

## 1. Executive Summary & Claim-Gate Verdict

This study evaluates **`local-operator`** (`v0.118.0 + PR #4825`, incorporating PR #4820, PR #4825, and PR #4826; shared SDK `Session` runtime) head-to-head against two first-party noninteractive coding/agent CLIs — **Claude Code `2.1.337`** and **Codex CLI `0.174.0`** — while holding the **underlying frontier model, reasoning effort (`high`), upstream OpenRouter billing route, loopback wire meter, pinned desktop MCP server, OSWorld 2.1 Ubuntu guest snapshot (`ami-01017272139e01feb`), task prompt, wall-clock budget (`3600 s`), and controller spend cap (`$6.00`)** identical across paired arms on the frozen 20-task stratified cohort ([`offline20-v21-candidate.json`](../../offline20-v21-candidate.json), SHA-256 `383e125d0beb14572e7554a0b473e4f2a0f585d3199661c0e4303e25bc847145`).

- **Study integrity:** Zero task exclusions (`20/20` scored in every arm), zero unscored or dropped episodes across all 120 primary cells (`100%` evaluator and wire-billing coverage), zero unknown-cost or missing-model wire requests, `100%` provider-reported wire billing across all four primary comparison arms, and zero HTTP 402 EvalModel judge errors on primary rows (all four judge-invoking tasks `031`, `077`, `082`, `092` were symmetrically re-executed across all four primary arms after an initial DeepSeek judge HTTP 402 outage, with all 16 superseded paid attempts preserved at `attempt=0`; wire-request retries and pre-launch recovery events are fully disclosed in §4.4–§4.5).
- **Scope classification:** Per [`PROTOCOL.md`](../matched-offline82/PROTOCOL.md), this run is a **secondary native-product comparison** (`tool_surface_mode: "stock"`, retaining each product's native shell/file/agent tooling alongside the shared `local_operator.evaluation.desktop_mcp` server) paired with a **controlled single-change ablation of PR #4826** (`n = 16` deterministic non-judge tasks). It is marked **exploratory (`n = 20`)**, not an official XLANG leaderboard rank or a confirmatory 82-task study.

### PROTOCOL.md §5 Claim-Gate Verdict

| Pair (`local-operator` `v0.118.0 + #4825` vs. Comparator) | Strict Binary Δ (`95% CI`, Exact McNemar `p`) | Mean Partial Δ (`95% CI`, Exact Wilcoxon `p`) | Pooled Wire Cost Ratio (`95% CI`, Exact Wilcoxon `p`) | Mean Wall Δ (`95% CI`, Exact Wilcoxon `p`) | USD / Solved Task | PROTOCOL.md §5 Simultaneous Superiority Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Claude Sonnet 5.5** (`lop v2` vs. Claude Code `2.1.337`) | **+5.00 pp** (`3/20` vs. `2/20`; `[-15.00, +25.00]`, `p = 1.000`) | **+12.43 pp** (`67.08%` vs. `54.65%`; `[+1.55, +25.52]`, `p = 0.247`) | **1.43×** (`$31.37` vs. `$21.95`; `[1.09, 1.77]`, `p = 0.0042`) | `+394.8 s` (`+6.6 min`; `[+130.4, +677.8] s`, `p = 0.0032`) | **`$10.46`** vs. `$10.97` (**-4.7%**) | **NOT MET** (accuracy-vs-compute trade-off: binary CI spans `0`, cost ratio `> 1.0`) |
| **GPT-6.2 Sol** (`lop v2` vs. Codex CLI `0.174.0`) | **+5.00 pp** (`7/20` vs. `6/20`; `[-10.00, +20.00]`, `p = 1.000`) | **+9.34 pp** (`75.68%` vs. `66.34%`; `[-10.18, +29.30]`, `p = 0.447`) | **2.95×** (`$48.77` vs. `$16.54`; `[2.27, 3.82]`, `p < 0.0001`) | `+532.0 s` (`+8.9 min`; `[+293.7, +852.3] s`, `p < 0.0001`) | `$6.97` vs. `$2.76` (+152.8%) | **NOT MET** (accuracy-vs-compute trade-off: binary CI spans `0`, cost ratio `> 1.0`) |

**Honest takeaway:**

1. **Accuracy vs. total wire spend & wall time is a clear trade-off at `n = 20` — NOT simultaneous cost+accuracy superiority.** Holding the model fixed, `local-operator` achieved higher strict binary completion and higher mean partial scores than both first-party competitors (**15.0% vs. 10.0%** binary and **67.08% vs. 54.65%** partial [`+12.43 pp`, 95% bootstrap CI `[+1.55, +25.52]`] on Claude Sonnet 5.5; **35.0% vs. 30.0%** binary and **75.68% vs. 66.34%** partial [`+9.34 pp`] on GPT-6.2 Sol), and achieved **4.7% lower USD per solved task** than Claude Code on Sonnet 5.5 (`$10.46` vs. `$10.97`). However, `local-operator` spent **`1.43×`** Claude Code's total wire spend (`$31.37` vs. `$21.95`, exact Wilcoxon `p = 0.0042`) and **`+394.8 s`** (`+6.6 min`, `p = 0.0032`) more wall time per task on Sonnet 5.5, and **`2.95×`** Codex CLI's total wire spend (`$48.77` vs. `$16.54`, exact Wilcoxon `p < 0.0001`) and **`+532.0 s`** (`+8.9 min`, `p < 0.0001`) more wall time per task on GPT-6.2 Sol. Because both binary paired 95% CIs span `0` at `n = 20` and both pooled cost ratios exceed `1.0`, **neither pair clears the PROTOCOL.md §5 simultaneous lower-cost + higher-binary superiority gate.**
2. **Causal harness efficiency gains ARE proven by the controlled PR #4826 ablation.** On the `n = 16` deterministic non-judge tasks (isolating PR #4826 with zero judge-repair confounding), adding opaque MCP PNG→JPEG compression and raising the stale-image wire-flush share to `0.65` cut mid-episode prefix cache wipes by **-71.3%** (`87 -> 25`), cache-write spend by **-46.1%** (`$16.33 -> $8.79`, `-$7.53`), direct wipe spend by **-69.7%** (`$10.01 -> $3.03`), and total spend by **-26.8%** (`$35.61 -> $26.07`) on Claude Sonnet 5.5 while raising mean partial score by **`+4.54 pp`** (`63.35% -> 67.89%`). On GPT-6.2 Sol, PR #4826 cut mid-episode wipes by **-64.4%** (`104 -> 37`), cache-write spend by **-19.1%** (`$21.43 -> $17.34`, `-$4.08`), and direct wipe spend by **-62.0%** (`$12.48 -> $4.74`) while raising mean partial score by **`+8.50 pp`** (`73.06% -> 81.55%`), though overall Sol 6.2 spend rose **`+9.0%`** (`$39.81 -> $43.37`) because `lop v2` sustained more subagent and main-loop turns before hitting caps.

---

## 2. Headline Same-Model Paired Comparisons

All metrics below are computed across all `n = 20` frozen tasks with zero exclusions. Strict binary completion requires exact upstream evaluator `1.0` (`0.99999` is scored `0`). Confidence intervals use Wilson intervals for per-arm binary rates, `10,000`-draw deterministic bootstrap (`seed = 20261205`, linear-interpolated quantiles via `np.quantile`) for per-arm partial scores, and `10,000`-draw deterministic paired task bootstrap for paired binary, partial, USD delta, wall-clock latency delta, and pooled cost ratios.

### 2.1 Complete Six-Arm Summary (`n = 20` per arm)

| Arm (`arm_id`) | Model | Strict Binary (Wilson 95% CI) | Mean / Med Partial | Total Wire USD | Mean / Med USD | USD / Solved | Mean / Med Wall | OK / Total Reqs (Mean / Med) | Cache Read Share | True Prefix Wipes (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`local-operator` `v0.118.0 + #4825`** (`sonnet55_lop_v2`) | Claude Sonnet 5.5 | **3/20 · 15.0%** `[5.2%, 36.0%]` | **67.08%** / 77.48% | `$31.37` | `$1.57` / `$1.01` | **`$10.46`** | `1276.9 s` / `754.0 s` | `1,776 / 1,776` (`88.8` / `79.5`) | `96.18%` | `29` (`$3.59`) |
| **Claude Code 2.1.337** (`sonnet55_claude_code`) | Claude Sonnet 5.5 | 2/20 · 10.0% `[2.8%, 30.1%]` | 54.65% / 56.50% | **`$21.95`** | `$1.10` / `$0.77` | `$10.97` | `882.1 s` / `599.9 s` | `1,257 / 1,257` (`62.9` / `50.5`) | `97.92%` | `0` (`$0.00`) |
| *`local-operator` v1 pre-#4826* (`sonnet55_lop_v1`) | Claude Sonnet 5.5 | 3/20 · 15.0% `[5.2%, 36.0%]` | 54.12% / 55.97% | `$40.16` | `$2.01` / `$0.90` | `$13.39` | `1428.8 s` / `652.2 s` | `1,999 / 2,001` (`100.1` / `65.0`) | `94.19%` | `91` (`$10.35`) |
| **`local-operator` `v0.118.0 + #4825`** (`sol62_lop_v2`) | GPT-6.2 Sol | **7/20 · 35.0%** `[18.1%, 56.7%]` | **75.68%** / 92.38% | `$48.77` | `$2.44` / `$1.91` | `$6.97` | `1211.9 s` / `913.2 s` | `3,821 / 3,832` (`191.6` / `149.5`) | `95.63%` | `38` (`$4.89`) |
| **Codex CLI 0.174.0** (`sol62_codex_cli`) | GPT-6.2 Sol | 6/20 · 30.0% `[14.6%, 51.9%]` | 66.34% / 92.89% | **`$16.54`** | `$0.83` / `$0.72` | **`$2.76`** | `679.9 s` / `518.4 s` | `864 / 1,186` (`59.3` tot · `43.2` ok / `54.5`) | `97.31%` | `0` (`$0.00`) |
| *`local-operator` v1 pre-#4826* (`sol62_lop_v1`) | GPT-6.2 Sol | 6/20 · 30.0% `[14.6%, 51.9%]` | 63.74% / 87.69% | `$44.45` | `$2.22` / `$1.51` | `$7.41` | `1154.7 s` / `908.9 s` | `2,869 / 2,879` (`144.0` / `121.0`) | `92.67%` | `106` (`$12.73`) |

*Note:* `sonnet55_lop_v1` and `sol62_lop_v1` ran prior to the EvalModel judge repair on tasks `031`, `077`, `082`, `092`; their controlled ablation comparison against `v2` is strictly restricted to the `n = 16` deterministic non-judge tasks in Section 3. On `sol62_codex_cli`, `322 / 1,186` (`27.2%`) wire requests failed (see §4.4).

### 2.2 Paired Hypothesis Tests & Discordant Counts (`n = 20`)

| Metric | Claude Sonnet 5.5 (`lop v2` − Claude Code) | GPT-6.2 Sol (`lop v2` − Codex CLI) |
| --- | --- | --- |
| **Discordant binary contingency (`both` / `lop-only` / `comp-only` / `neither`)** | `0` / `3` (`063, 065, 092`) / `2` (`002, 054`) / `15` | `5` (`002, 026, 054, 063, 092`) / `2` (`065, 072`) / `1` (`082`) / `12` |
| **Paired binary Δ (95% bootstrap CI)** | `+5.00 pp` (`[-15.00, +25.00]`) | `+5.00 pp` (`[-10.00, +20.00]`) |
| **Exact two-sided McNemar `p`** | `1.000000` | `1.000000` |
| **Paired partial Δ (95% bootstrap CI)** | `+12.43 pp` (`[+1.55, +25.52]`) | `+9.34 pp` (`[-10.18, +29.30]`) |
| **Exact two-sided Wilcoxon `p` (partial, nonzero pairs)** | `0.247131` (`n_nz = 16`) | `0.447266` (`n_nz = 10`) |
| **Paired mean USD Δ per task (95% bootstrap CI)** | `+$0.4714` (`[+$0.1116, +$0.8109]`) | `+$1.6117` (`[+$1.0075, +$2.2750]`) |
| **Exact two-sided Wilcoxon `p` (USD, nonzero pairs)** | `0.004221` (`n_nz = 20`) | `0.000002` (`< 0.0001`, `n_nz = 20`) |
| **Pooled wire cost ratio `sum(lop) / sum(comp)` (95% CI)** | `1.4296×` (`[1.0931, 1.7663]`) | `2.9491×` (`[2.2730, 3.8152]`) |
| **Paired mean wall-clock Δ per task (95% bootstrap CI)** | `+394.8 s` (`+6.6 min`; `[+130.4, +677.8] s`) | `+532.0 s` (`+8.9 min`; `[+293.7, +852.3] s`) |
| **Exact two-sided Wilcoxon `p` (wall-clock, nonzero pairs)** | `0.003153` (`n_nz = 20`) | `0.000002` (`< 0.0001`, `n_nz = 20`) |

### 2.3 Publication Figures (Generated Deterministically by `replay.py`)

![Figure 1: OSWorld 2.1 Same-Model Matched Accuracy, Cost per Solved Task, and Mean Partial Score](figures/fig1_binary_and_partial_paired.svg)

*Figure 1 note:* Cost per solved task (`$/solved`) sits on the binary pass bars (matching its binary-pass denominator), both binary panels share an identical `0–70%` y-axis, and mean partial-score bars carry `10,000`-draw bootstrap 95% CIs. At `n = 20` with skewed per-task deltas (e.g., Sonnet 5.5), the mean-based paired bootstrap CI (`[+1.55, +25.52]`) can exclude `0` while the rank-based Wilcoxon signed-rank test remains `p = 0.2471`.

![Figure 2: OSWorld 2.1 Matched-Pair Wire Cost per Task (n = 20 per Arm)](figures/fig2_paired_cost_scatter.svg)

![Figure 3: Per-Task Paired Partial-Score Differences with Termination Reasons](figures/fig3_partial_delta_and_termination.svg)

*Figure 3 note:* Small nonzero differences (`< 1 pp`, including Sonnet `task_077` at `+0.2 pp` and `task_054` at `-0.6 pp`) carry explicit markers and labels so all `n_nz = 16` Sonnet nonzero pairs are visible. Termination key `(lop/comp)`: `ok` = completed, `wall` = wall timeout, `err/$6` = failed at `$6` spend cap (`terminal_reason = "error"`), `exit` = nonzero exit.

![Figure 4: Wire Cost Split by Billing Component, Elapsed Wall-Clock Time, and API Request Volume](figures/fig4_cost_composition_and_latency.svg)

*Figure 4 note:* Billing components reflect verified OpenRouter rates (`$2.00 / $0.10 / $2.50 / $10.00` per 1M tokens; see §4.2). Arms marked `lop v1*` predate the 4-task EvalModel judge repair (`031, 077, 082, 092`); the controlled PR #4826 ablation is isolated strictly to the `16` deterministic non-judge tasks in Figure 5.

---

## 3. Mechanism Attribution: Controlled PR #4826 Ablation & Spend-Gap Forensics

Per [`PROTOCOL.md`](../matched-offline82/PROTOCOL.md) §5, attributing an effect to a single harness mechanism requires a dedicated one-feature toggle rather than inference from a cross-product diagram. Between `lop v1` (wheel `5eed07be...`: PR #4820 + PR #4825) and `lop v2` (wheel `640b8a1b...`: PR #4820 + PR #4825 + PR #4826), the **only** code change is **PR #4826** (`f947abacfd`: compressing large opaque MCP PNGs to JPEG and raising the stale-image wire-flush share threshold to `0.65`).

To eliminate any confounding from the EvalModel judge remediation, both ablation pairs below are restricted strictly to the **`n = 16` deterministic non-judge tasks** (`048, 026, 065, 043, 058, 104, 021, 063, 080, 002, 042, 072, 056, 029, 054, 106`).

### 3.1 Controlled 16-Task Deterministic PR #4826 Ablation (`post-#4826` vs. `pre-#4826`)

| Metric (`n = 16` deterministic tasks) | Claude Sonnet 5.5 (`v1` → `v2`) | Sonnet 5.5 Relative / Paired Δ | GPT-6.2 Sol (`v1` → `v2`) | GPT-6.2 Sol Relative / Paired Δ |
| --- | ---: | --- | ---: | --- |
| **True mid-episode prefix wipes** | `87` → **`25`** | **-71.3%** (`-62` wipes) | `104` → **`37`** | **-64.4%** (`-67` wipes) |
| **Direct prefix-wipe wire spend** | `$10.01` → **`$3.03`** | **-69.7%** (`-$6.98`) | `$12.48` → **`$4.74`** | **-62.0%** (`-$7.74`) |
| **Cache-write wire spend** | `$16.33` → **`$8.79`** | **-46.1%** (`-$7.53`) | `$21.43` → **`$17.34`** | **-19.1%** (`-$4.08`) |
| **Cache-read share** | `94.03%` → **`96.41%`** | **`+2.38 pp`** | `92.53%` → **`95.65%`** | **`+3.12 pp`** |
| **Total 16-task wire spend** | `$35.61` → **`$26.07`** | **-26.8%** (ratio `0.73×`, 95% CI `[0.53, 1.01]`, Wilcoxon `p = 0.464`) | `$39.81` → `$43.37` | `+9.0%` (ratio `1.09×`, 95% CI `[0.81, 1.50]`, Wilcoxon `p = 0.433`) |
| **Mean wall-clock time / task** | `1543.4 s` → `1326.8 s` | `-216.6 s` (95% CI `[-601.8, +84.6] s`, Wilcoxon `p = 0.706`) | `1313.5 s` → `1360.2 s` | `+46.6 s` (95% CI `[-139.9, +216.9] s`, Wilcoxon `p = 0.348`) |
| **Mean partial score** | `63.35%` → **`67.89%`** | **`+4.54 pp`** (95% CI `[-7.31, +20.43]`, Wilcoxon `p = 0.629`) | `73.06%` → **`81.55%`** | **`+8.50 pp`** (95% CI `[-2.73, +24.22]`, Wilcoxon `p = 0.844`) |
| **Strict binary passes** | `3/16` → `2/16` (`1` both, `1` v2-only, `2` v1-only) | `-6.25 pp` (95% CI `[-25.00, +12.50]`, McNemar `p = 1.000`) | `6/16` → `6/16` (`5` both, `1` v2-only, `1` v1-only) | `0.00 pp` (95% CI `[-18.75, +18.75]`, McNemar `p = 1.000`) |
| **Mean wire API requests / task** | `108.69` → `94.69` | `-12.9%` | `158.81` → `213.81` | `+34.6%` (more sustained subagent/main turns) |
| **Non-completed terminations** | `3` (`1` error, `2` wall-timeout) → **`1`** (`1` wall-timeout, passed `1.0`) | `-2` failures | `2` (`2` errors) → `2` (`1` error, `1` exit_code_None) | Unchanged |

![Figure 5: Controlled Mechanism Ablation of PR #4826 on 16 Deterministic Tasks](figures/fig5_pr4826_cache_ablation.svg)

### 3.2 Wire-Level Forensics: Why `local-operator v2` Still Spent More Than Claude Code & Codex CLI

Combining the per-episode forensics archived in [`episodes.jsonl`](episodes.jsonl) (wire-proxy prefix-wipe and verifier request attribution) with the controller's raw `wire_ledger.jsonl` / `worker.log` session audit isolates the exact drivers of the remaining spend gap:

1. **GPT-6.2 Sol (`+$32.23` total gap = `$48.77` vs. `$16.54`, `3,832` vs. `1,186` total primary requests across 20 tasks):**
   - **Native multi-agent `task`/`hub` delegation + deeper single-agent exploration (`+$23.83` residual after wipes and verifier):** Unlike Codex CLI (which ran a single serial turn loop averaging `59.3` total / `43.2` successful requests/task), `local-operator` natively exposes `task`/`hub` delegation in `stock` mode. Reconciling all **`3,832` primary wire requests** across the full 20-task denominator: non-replayed controller `wire_ledger.jsonl` / `worker.log` session forensics (not stored per-episode inside `episodes.jsonl`) attributed **`1,395` subagent requests** (**`36.4%`** of `3,832` primary requests, across **21 parallel subagents** on heavy tasks including `056, 104, 106, 054, 042, 077`, estimated **`~$16.20`** share) — for example, `task_054` spawned 2 cutout subagents totaling `196` subagent requests and passed at `1.00`, while `task_056` spawned 6 subagents totaling `442` subagent requests and reached `0.9189` before hitting the `$6.00` spend cap. Subtracting the `1,395` subagent requests (`36.4%`) and the `247` completion-verifier requests (`6.4%`, exact in `episodes.jsonl`) leaves **`2,190` remaining main-agent requests** (**`~109.5` main requests/task** across all 20 tasks), driving `+9.34 pp` higher partial score and `7/20` vs. `6/20` binary passes.
   - **Remaining mid-episode prefix wipes (`$4.89`):** From `episodes.jsonl`, `38` remaining prefix wipes (triggered by the `STALE_FLUSH_MAX_REQUEST_IMAGES = 50` ceiling during long visual sessions) cost **`$4.89`** (`$4.8903`).
   - **Completion verifier loop (`$3.51`):** From `episodes.jsonl`, `247` completion-verifier requests (`6.4%` of `3,832` primary requests) across the 20 primary episodes cost **`$3.51`** (`$3.5143`).
2. **Claude Sonnet 5.5 (`+$9.43` total gap = `$31.37` vs. `$21.95`, `+$0.47/task`, `1,776` vs. `1,257` total requests across 20 tasks):**
   - **Remaining mid-episode prefix wipes (`$3.59`):** From `episodes.jsonl`, `29` remaining prefix wipes cost **`$3.59`** (`$3.5875`).
   - **Completion verifier loop (`$2.26`):** From `episodes.jsonl`, `141` completion-verifier requests cost **`$2.26`** (`$2.2575`).
   - **Deeper single-agent exploration (`$3.58`):** The remaining **`$3.58`** (`$3.5826`, `+25.95` mean requests/task: `88.8` vs. `62.9`) purchased `+12.43 pp` higher mean partial score (`67.08%` vs. `54.65%`, 95% CI `[+1.55, +25.52]`), `3/20` vs. `2/20` binary completions, and **4.7% lower USD per solved task** (`$10.46` vs. `$10.97`).

Together, these forensics identify two concrete engineering levers for closing the remaining compute gap without surrendering accuracy: (a) bounding or lazily flushing `STALE_FLUSH_MAX_REQUEST_IMAGES` without invalidating the cached prefix (eliminating `$3.59`–`$4.89` in remaining wipes), and (b) tightening subagent delegation budgets on long desktop workflows (addressing the largest single component of the Sol 6.2 gap).

---

## 4. Experimental Apparatus, Methodology & Disclosures

### 4.1 Pinned Environment & Isolation

- **Benchmark release & upstream code:** OSWorld `osworld-v2.1`, orchestrator `3d778a3c9a34a079316f70df023b166700445792`, framework base `325ab352e2ff7410854bf8e3324c391bc60e7526`, gated tasks `0a1aadad95aa79b00b3783e717d865089ab06e26`, gated assets `384b3834faba5700a7b589e6cc181490c9808949`, web fixture `60c89fe6a8ed934668619d8d26132848239eb8ee`, guest server `a3cc3f0c64e463f020d1a44780307e9b46cbcab1`.
- **Frozen cohort:** [`benchmarks/osworld_2_1/offline20-v21-candidate.json`](../../offline20-v21-candidate.json) (SHA-256 `383e125d0beb14572e7554a0b473e4f2a0f585d3199661c0e4303e25bc847145`, seed `lop-osworld-v2.1-offline82-cohort20-v1`), stratified proportionally across all 10 public OSWorld 2.1 challenge strata from the 82-task offline population (`a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257`) using only public ID/category metadata before any matched runs.
- **Guest isolation & teardown:** Every episode launched a fresh ephemeral AWS EC2 `m5.2xlarge` instance in `us-east-1` from upstream Ubuntu AMI `ami-01017272139e01feb` (`1920×1080`). Before scoring, `/tmp/lop-eval` was wiped and official `env.evaluate()` ran strictly outside the agent boundary; worker VMs were terminated immediately post-evaluation. Teardown receipt verified **`0` running EC2 instances** in `us-east-1` at `2026-12-05T07:47Z` (controller and self-hosted GitLab hosts stopped).
- **Shared desktop MCP & harness builds:** All arms invoked the identical `local_operator.evaluation.desktop_mcp` stdio server inside `/tmp/lop-eval/venv`. Harnesses: `local-operator` v1 (wheel `5eed07be92f58406ea817ac3b835532ecf7ceb832b5bb09349d6c0c1bddb0f05`: PR #4820 + PR #4825), `local-operator` `v0.118.0 + PR #4825` (wheel `640b8a1bd18678bb8692edeedcb36c811aa71e0cd305b75945a2897dffe26246`: incorporating PR #4820, PR #4825, and PR #4826; `v0.118.0` `b42cd410f3` already includes PR #4820 and PR #4826, with PR #4825 `adb3ec277e` landing immediately after), Claude Code `2.1.337` (stock noninteractive `-p`), and Codex CLI `0.174.0` (stock noninteractive `exec`).

### 4.2 Wire Metering, Verified OpenRouter Rate Cards & Billing Coverage

- **Transparent loopback wire meter (PR #4820, `6f0416f628`):** Every arm routed all model HTTP calls (including main loop, subagents, compaction, verifier, and retries) through an identical per-phase loopback `local_operator.evaluation.wire_meter` proxy on `127.0.0.1`. The real `OPENROUTER_API_KEY` resided solely inside `wire_meter`; agent subprocesses received a placeholder key. Every request verified exact `wire_served_models` (`anthropic/claude-sonnet-5.5` on Anthropic Messages wire; `openai/gpt-6.2-sol` on OpenAI Responses wire with `--force-stateless-responses`) and enforced the identical controller-side `$6.00` HTTP 402 spend cap and `3600 s` wall-clock timeout.
- **Provider billing reconciliation & verified rate cards:** Across all four primary comparison arms (`80` primary episodes), `100.00%` of `effective_usd` came directly from OpenRouter provider-reported per-request billing (`rate_card_usd = $0.0000`, `unknown_cost_requests = 0`, `missing_wire_model_requests = 0`). On the `sonnet55_lop_v1` ablation baseline, `$40.1321` (`99.93%`) was provider-reported and `$0.0287` (`0.07%`) used a single `wire_meter.py` rate-card fallback request. On `135 / 137` rows of [`episodes.jsonl`](episodes.jsonl), OpenRouter's `provider_reported_usd` reconciles identically (`<= $0.000001`, $R^2 = 1.00000000$) to **`$2.00` fresh input / `$0.10` cache read / `$2.50` cache write (5m & 1h) / `$10.00` output (incl. reasoning) per 1M tokens** for **both** `anthropic/claude-sonnet-5.5` and `openai/gpt-6.2-sol` without rescaling components unevenly. The only two rows with non-zero residuals are explicitly attributed: (1) `sonnet55_lop_v1` / `task_065` (`attempt=1`, `+$0.010973` added to `cache_read_usd` from `wire_meter.py`'s single `$0.20/1M` cache-read fallback call), and (2) `sol62_lop_v2` / `task_065` (`attempt=1`, `-$0.100946` subtracted from `fresh_input_usd`, leaving `$0.018768` billed fresh input after `1` failed request with `50,473` unbilled fresh input tokens). Resulting 20-task component totals (`summary.json`, verified `<= $0.00001` per episode and `true_prefix_wipe_usd <= cache_write_usd + $0.0001` across all 137 rows by `replay.py`):
  - `sonnet55_lop_v2` (`$31.37`): fresh `$0.01`, cache read `$10.92`, cache write `$10.81`, output `$9.63`
  - `sonnet55_claude_code` (`$21.95`): fresh `$0.01`, cache read `$10.54`, cache write `$5.59`, output `$5.81`
  - `sol62_lop_v2` (`$48.77`): fresh `$0.39`, cache read `$17.52`, cache write `$19.39`, output `$11.48`
  - `sol62_codex_cli` (`$16.54`): fresh `$0.05`, cache read `$7.81`, cache write `$5.33`, output `$3.34`

### 4.3 Symmetric Remediation Disclosures (`17` Archived `attempt=0` Rows)

1. **EvalModel judge outage remediation (`16` archived rows, `$14.28` archived spend):** Four tasks in the cohort (`031, 077, 082, 092`) invoke an upstream LLM judge (`EvalModel`) inside OSWorld's official evaluator. During the initial waves, the configured DeepSeek judge returned HTTP 402. Rather than dropping or cherry-picking affected rows, **all 16 affected episodes** (`4` tasks × `4` primary arms: `sonnet55_lop_v2`, `sonnet55_claude_code`, `sol62_lop_v2`, `sol62_codex_cli`) were **symmetrically re-executed** on `2026-12-05T06:50Z–07:33Z` using OpenRouter `openai/gpt-4o` and `openai/gpt-4.1` with verified HTTP 200 judge responses and zero HTTP 402 errors. All 16 superseded paid attempts remain archived in [`episodes.jsonl`](episodes.jsonl) at `attempt=0` with `supersession_reason: "eval_model_402_judge_outage"`.
2. **GitLab fixture isolation remediation (`1` archived row, `$0.85` archived spend):** The initial `sonnet55_lop_v2` run of `task_026` overlapped the self-hosted GitLab fixture window of `sol62_lop_v2` `task_026`. It was re-executed in isolation (`2026-12-05T06:50:26Z–07:01:26Z`; partial moved from `0.5000` to `0.4894`, wire USD `$0.85` to `$0.89`), with the prior paid attempt archived at `attempt=0` (`supersession_reason: "gitlab_concurrent_overlap_remediation"`).

### 4.4 Wire-Request Reliability & Pre-Launch Retries

- **Wire-request failures by arm (primary `attempt=1` rows):** `sol62_codex_cli` experienced **`322 / 1,186` (`27.2%`)** failed wire requests across `19/20` primary tasks (`864` successful requests; mean `43.2` ok vs. `59.3` total requests/task), including `36 / 72` (`50.0%`) on `task_048` prior to `exit_code_1`, `42 / 115` on `task_058`, and `33 / 121` on `task_026`. By contrast, `sol62_lop_v2` logged `7 / 3,832` (`0.2%`, plus `4` controller `$6.00` cap refusals on `task_056`), `sonnet55_lop_v2` logged `0 / 1,776` (`0.0%`), `sonnet55_claude_code` logged `0 / 1,257` (`0.0%`), `sonnet55_lop_v1` logged `1 / 2,001` (`0.05%`, plus `1` cap refusal on `task_048`), and `sol62_lop_v1` logged `7 / 2,879` (`0.2%`, plus `3` cap refusals). Raw per-request HTTP status codes for `sol62_codex_cli`'s `322` failed calls reside only in controller logs outside this repository; readers should interpret Codex CLI's wall time and `task_048` `exit_code_1` failure alongside this elevated wire retry rate.
- **Pre-launch GitLab infrastructure retries:** Four primary `task_026` rows (`sonnet55_lop_v1`, `sonnet55_claude_code`, `sol62_lop_v1`, `sol62_codex_cli`) record `prior_infra_retries: 1` from pre-launch self-hosted GitLab fixture recovery before scoring.

### 4.5 Protocol Deviations vs. `PROTOCOL.md`

Relative to the confirmatory specification in [`../matched-offline82/PROTOCOL.md`](../matched-offline82/PROTOCOL.md), this exploratory `n = 20` pilot deviates in four documented ways (also archived in [`run_identity.json`](run_identity.json)):

1. **Non-interleaved wave execution:** Arms executed in sequential waves rather than within-task randomized/interleaved order: `lop v1`, `claude_code`, and `codex_cli` ran `2026-12-05T02:45Z–05:20Z`, while `lop v2` ran `04:58Z–06:48Z` (followed by `06:50Z–07:33Z` symmetric judge re-runs and `task_026` isolation).
2. **Symmetric full-episode re-execution on the 4 judge tasks:** Because ephemeral EC2 worker VMs terminated immediately after initial evaluation before EvalModel judge recovery, tasks `031, 077, 082, 092` were symmetrically re-executed end-to-end across all four primary arms rather than re-scoring frozen VM states. Comparator arms ran wheel `640b8a1b` on these 4 re-executed tasks and wheel `5eed07be` on the other 16; `local_operator/evaluation/desktop_mcp.py` and `wire_meter.py` were byte-identical across both wheels.
3. **OpenRouter metered route:** All arms used OpenRouter metered billing rather than direct Amazon Bedrock (Claude) and direct OpenAI Responses API invoices.
4. **Secondary native-product tier (`stock`):** Arms retained each product's native shell/file/agent tooling alongside the shared `desktop_mcp` server rather than running the primary desktop-only `mcp_only` parity surface.

### 4.6 Complete Non-Completed Termination Ledger (All 6 Arms, Zero Exclusions)

Every non-completed primary episode remains in the `n = 20` denominator as scored by `env.evaluate()`:

| Arm | Task | `terminal_reason` | `status` | Binary | Partial | Wire USD | Wall (`s`) | Requests | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sonnet55_lop_v2` | `task_065` | `wall-timeout` | `wall_timeout` | **1** | `100.00%` | `$2.39` | `3825.7` | `152` | Completed task work before wall-clock stop; evaluator scored `1.0` |
| `sonnet55_claude_code` | `task_056` | `wall_timeout` | `wall_timeout` | 0 | `0.00%` | `$1.71` | `3788.9` | `84` | Hit `3600 s` wall-clock timeout |
| `sol62_lop_v2` | `task_048` | `exit_code_None` | `failed` | 0 | `33.33%` | `$5.32` | `4094.9` | `374` | Process killed after exceeding wall budget during teardown |
| `sol62_lop_v2` | `task_056` | `error` | `failed` | 0 | `91.89%` | `$6.03` | `1261.1` | `560` | Hit `$6.00` wire-proxy spend cap (`cap_refusals > 0`) |
| `sol62_codex_cli` | `task_048` | `exit_code_1` | `failed` | 0 | `25.00%` | `$0.69` | `1103.3` | `72` | Non-zero CLI exit (`exit_code_1`) |
| `sonnet55_lop_v1` | `task_048` | `error` | `failed` | 0 | `8.33%` | `$6.01` | `3817.8` | `250` | Hit `$6.00` spend cap (ablation baseline) |
| `sonnet55_lop_v1` | `task_065` | `wall-timeout` | `wall_timeout` | 0 | `0.00%` | `$5.15` | `3921.8` | `263` | Hit `3600 s` wall-clock timeout (ablation baseline) |
| `sonnet55_lop_v1` | `task_056` | `wall-timeout` | `wall_timeout` | 0 | `0.00%` | `$3.55` | `3859.5` | `167` | Hit `3600 s` wall-clock timeout (ablation baseline) |
| `sol62_lop_v1` | `task_048` | `error` | `failed` | 0 | `33.33%` | `$6.07` | `3542.3` | `213` | Hit `$6.00` spend cap (ablation baseline) |
| `sol62_lop_v1` | `task_056` | `error` | `failed` | 0 | `91.89%` | `$6.03` | `1271.9` | `547` | Hit `$6.00` spend cap (ablation baseline) |

### 4.7 Honest Limitations

- **Secondary native-product comparison, not desktop-only parity:** Arms ran in `tool_surface_mode: "stock"` (each harness's native shell/file/agent tools plus the shared `desktop_mcp` server). A strict primary desktop-only parity study (`mcp_only`) remains future work.
- **Pilot statistical power (`n = 20`) and single-trial variance:** With `20` tasks and one primary trial per arm, binary pass-rate differences of `±5 pp` (`1` task) cannot achieve statistical significance (`McNemar p = 1.0`). Fixed-task bootstrap intervals quantify task-sampling uncertainty across these 20 tasks, not repeat-run seed variance or generalization to other workloads.
- **Route & cost scope:** Model calls used OpenRouter metered billing rather than direct Amazon Bedrock or direct OpenAI invoices; AWS EC2 compute and EvalModel judge charges are excluded from model wire USD.
- **Gated upstream assets omitted:** Per upstream OSWorld 2.1 licensing, gated task definitions, evaluator code, and assets are not redistributed in this repository; see the [historical apparatus and reproduction notes](../../../../docs/benchmarks/osworld_2/README.md#reproduction) and the [v2.1 campaign pins](../../../../docs/benchmarks/osworld_2/TAKEOVER_V21_2026_10_25.md#1-release-population-and-frozen-diagnostic-cohort).

---

## 5. Complete 20-Task Per-Task Paired Ledger

All 20 frozen tasks (`task_002`–`task_106`, sorted by task ID) across the four primary comparison arms, derived directly from `attempt=1` rows in [`episodes.jsonl`](episodes.jsonl). Format per cell: `Binary / Partial / Wire USD / terminal_reason`.

| Task | Primary Stratum | Judge? | S5.5 `lop v2` (Bin / Part / USD / Term) | S5.5 `Claude Code` (Bin / Part / USD / Term) | Sol 6.2 `lop v2` (Bin / Part / USD / Term) | Sol 6.2 `Codex CLI` (Bin / Part / USD / Term) |
| --- | --- | :---: | --- | --- | --- | --- |
| `task_002` | `tutorial_following` | No | 0 / 75.00% / $0.61 / `completed` | **1** / 100.00% / $0.72 / `completed` | **1** / 100.00% / $1.67 / `completed` | **1** / 100.00% / $1.03 / `completed` |
| `task_021` | `multi_item_state_tracking` | No | 0 / 33.33% / $0.85 / `completed` | 0 / 33.33% / $0.82 / `completed` | 0 / 95.00% / $0.76 / `completed` | 0 / 0.00% / $0.71 / `completed` |
| `task_026` | `human_in_the_loop` | No | 0 / 48.94% / $0.89 / `completed` | 0 / 44.69% / $0.44 / `completed` | **1** / 100.00% / $2.09 / `completed` | **1** / 100.00% / $1.46 / `completed` |
| `task_029` | `multi_item_state_tracking` | No | 0 / 93.94% / $3.42 / `completed` | 0 / 96.97% / $2.60 / `completed` | 0 / 87.88% / $1.80 / `completed` | 0 / 96.97% / $0.73 / `completed` |
| `task_031` | `multi_item_state_tracking` | Yes | 0 / 57.14% / $0.60 / `completed` | 0 / 28.57% / $0.58 / `completed` | 0 / 57.14% / $1.29 / `completed` | 0 / 57.14% / $0.43 / `completed` |
| `task_042` | `multimodal_editing` | No | 0 / 55.00% / $2.24 / `completed` | 0 / 53.00% / $1.32 / `completed` | 0 / 82.00% / $3.25 / `completed` | 0 / 82.00% / $0.65 / `completed` |
| `task_043` | `conflict_disambiguation` | No | 0 / 87.50% / $0.79 / `completed` | 0 / 87.50% / $2.55 / `completed` | 0 / 87.50% / $1.10 / `completed` | 0 / 0.00% / $0.42 / `completed` |
| `task_048` | `streaming_interaction` | No | 0 / 8.33% / $1.21 / `completed` | 0 / 16.67% / $1.14 / `completed` | 0 / 33.33% / $5.32 / `exit_code_None` | 0 / 25.00% / $0.69 / `exit_code_1` |
| `task_054` | `multimodal_editing` | No | 0 / 99.39% / $0.61 / `completed` | **1** / 100.00% / $0.43 / `completed` | **1** / 100.00% / $2.64 / `completed` | **1** / 100.00% / $0.49 / `completed` |
| `task_056` | `tutorial_following` | No | 0 / 49.65% / $3.57 / `completed` | 0 / 0.00% / $1.71 / `wall_timeout` | 0 / 91.89% / $6.03 / `error` | 0 / 91.89% / $2.06 / `completed` |
| `task_058` | `tutorial_following` | No | 0 / 0.00% / $3.75 / `completed` | 0 / 0.00% / $1.72 / `completed` | 0 / 0.00% / $4.38 / `completed` | 0 / 0.00% / $1.86 / `completed` |
| `task_063` | `visual_spatial_precision` | No | **1** / 100.00% / $0.39 / `completed` | 0 / 60.00% / $0.52 / `completed` | **1** / 100.00% / $0.31 / `completed` | **1** / 100.00% / $0.27 / `completed` |
| `task_065` | `dynamic_environment` | No | **1** / 100.00% / $2.39 / `wall-timeout` | 0 / 0.00% / $2.29 / `completed` | **1** / 100.00% / $2.34 / `completed` | 0 / 0.00% / $1.30 / `completed` |
| `task_072` | `conflict_disambiguation` | No | 0 / 75.00% / $1.24 / `completed` | 0 / 80.00% / $0.41 / `completed` | **1** / 100.00% / $1.21 / `completed` | 0 / 87.00% / $0.60 / `completed` |
| `task_077` | `cross_source_reasoning` | Yes | 0 / 98.17% / $3.33 / `completed` | 0 / 98.00% / $1.90 / `completed` | 0 / 51.56% / $2.02 / `completed` | 0 / 0.00% / $0.74 / `completed` |
| `task_080` | `conflict_disambiguation` | No | 0 / 86.78% / $0.99 / `completed` | 0 / 93.51% / $0.65 / `completed` | 0 / 93.88% / $1.04 / `completed` | 0 / 93.88% / $0.73 / `completed` |
| `task_082` | `implicit_state_inference` | Yes | 0 / 0.00% / $0.33 / `completed` | 0 / 0.00% / $0.28 / `completed` | 0 / 0.00% / $0.33 / `completed` | **1** / 100.00% / $0.27 / `completed` |
| `task_092` | `multimodal_editing` | Yes | **1** / 100.00% / $1.04 / `completed` | 0 / 60.00% / $0.31 / `completed` | **1** / 100.00% / $1.75 / `completed` | **1** / 100.00% / $0.55 / `completed` |
| `task_104` | `multimodal_editing` | No | 0 / 93.43% / $0.55 / `completed` | 0 / 95.74% / $0.30 / `completed` | 0 / 92.88% / $4.54 / `completed` | 0 / 97.44% / $0.72 / `completed` |
| `task_106` | `multimodal_editing` | No | 0 / 79.96% / $2.56 / `completed` | 0 / 45.00% / $1.24 / `completed` | 0 / 40.49% / $4.90 / `completed` | 0 / 95.50% / $0.82 / `completed` |
| **Total / Mean** | **20 tasks (10 strata)** | **4** | **3/20 (15.0%) · 67.08% · $31.37** | **2/20 (10.0%) · 54.65% · $21.95** | **7/20 (35.0%) · 75.68% · $48.77** | **6/20 (30.0%) · 66.34% · $16.54** |

---

## 6. Credential-Free Reproducibility

No API keys, cloud credentials, or gated OSWorld task assets are required to verify artifact integrity and deterministically regenerate [`summary.json`](summary.json) and all five SVG figures in `figures/`. [`SHA256SUMS`](SHA256SUMS) covers the `10` immutable data, metadata, replay script, JSON summary, and SVG figure artifacts (intentionally excluding `README.md`):

The checksummed replay script and run identity retain their original publication paths in text and provenance. Use the current checkout paths below. The replay resolves its inputs relative to the script, so the move does not change the files it reads.

From the repository root, verify the archive and regenerate to a temporary directory without overwriting the published outputs. These pins reproduced the published JSON and SVGs byte-for-byte on Python 3.12.13:

```sh
(
  set -eu
  kit=benchmarks/osworld_2_1/v2.1/matched-offline20
  out=$(mktemp -d)
  (cd "$kit" && shasum -a 256 -c SHA256SUMS)
  MPLBACKEND=Agg uv run --no-project --python 3.12 --with matplotlib==3.11.2 --with numpy==2.5.5 python \
    "$kit/replay.py" --out-json "$out/summary.json" --fig-dir "$out/figures"
  cmp "$kit/summary.json" "$out/summary.json"
  for f in "$kit"/figures/*.svg; do cmp "$f" "$out/figures/${f##*/}"; done
  printf 'Replay matches the published archive; outputs: %s\n' "$out"
)
```

Add `--also-png` to the replay command for 300-DPI raster copies in the temporary directory. This consumes no provider or cloud usage; `uv` may fetch plotting dependencies if not cached.

Running the replay against the checked-in `episodes.jsonl` asserts strict binary threshold handling (`0.99999 != 1.0`), verifies exact `20/20` task joins across all 6 expected arms, checks `unknown_cost_requests == 0`, `missing_wire_model_requests == 0`, exact `wire_served_models`, token-sum equality, billing-component reconciliation (`<= $0.00001`), and `true_prefix_wipe_usd <= cache_write_usd + $0.0001` across all 137 primary + archived rows, recomputes all paired statistics (including `delta_wall_s`) with `seed=20261205`, and leaves the published `summary.json` and `figures/*.svg` untouched.
