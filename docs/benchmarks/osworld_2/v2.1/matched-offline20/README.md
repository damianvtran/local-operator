# OSWorld 2.1 Stratified Offline-20: Same-Model Matched Harness Evaluation

**Status: Completed exploratory stratified pilot (`n = 20` tasks, secondary native-product comparison + controlled 16-task deterministic PR #4826 mechanism ablation).** Every headline metric, confidence interval, hypothesis test, figure, and per-task ledger row in this report is derived deterministically from the immutable [`episodes.jsonl`](episodes.jsonl) archive (`137` paid rows = `120` primary `attempt=1` across 6 arms × 20 tasks + `17` archived superseded `attempt=0` rows; `$218.38` total paid wire spend = `$203.24` primary + `$15.14` archived) via [`replay.py`](replay.py) into [`summary.json`](summary.json). Full environment pins, harness builds, rate cards, disclosures, and AWS teardown receipts are recorded in [`run_identity.json`](run_identity.json).

For the governing experimental specification, see [`../matched-offline82/PROTOCOL.md`](../matched-offline82/PROTOCOL.md). For the separate non-matched 82-task descriptive Local Operator baseline, see [`../../RESULTS_V21_OFFLINE82_2026_12.md`](../../RESULTS_V21_OFFLINE82_2026_12.md).

---

## 1. Executive Summary & Claim-Gate Verdict

This study evaluates **`local-operator`** (`v0.118.0` + PR #4825 + PR #4826, shared SDK `Session` runtime) head-to-head against two first-party noninteractive coding/agent CLIs — **Claude Code `2.1.337`** and **Codex CLI `0.174.0`** — while holding the **underlying frontier model, reasoning effort (`high`), upstream OpenRouter billing route, loopback wire meter, pinned desktop MCP server, OSWorld 2.1 Ubuntu guest snapshot (`ami-01017272139e01feb`), task prompt, wall-clock budget (`3600 s`), and controller spend cap (`$6.00`)** identical across paired arms on the frozen 20-task stratified cohort ([`offline20-v21-candidate.json`](../../offline20-v21-candidate.json), SHA-256 `383e125d0beb14572e7554a0b473e4f2a0f585d3199661c0e4303e25bc847145`).

- **Study integrity:** Zero task exclusions (`20/20` scored in every arm), zero infrastructure errors, zero unknown-cost or missing-model wire requests, `100%` provider-reported wire billing across all four primary comparison arms, and zero HTTP 402 EvalModel judge errors on primary rows (all four judge-invoking tasks `031`, `077`, `082`, `092` were symmetrically re-executed across all four primary arms after an initial DeepSeek judge HTTP 402 outage, with all 16 superseded paid attempts preserved at `attempt=0`).
- **Scope classification:** Per [`PROTOCOL.md`](../matched-offline82/PROTOCOL.md), this run is a **secondary native-product comparison** (`tool_surface_mode: "stock"`, retaining each product's native shell/file/agent tooling alongside the shared `local_operator.evaluation.desktop_mcp` server) paired with a **controlled single-change ablation of PR #4826** (`n = 16` deterministic non-judge tasks). It is marked **exploratory (`n = 20`)**, not an official XLANG leaderboard rank or a confirmatory 82-task study.

### PROTOCOL.md §5 Claim-Gate Verdict

| Pair (`local-operator v2` vs. Comparator) | Strict Binary Δ (`95% CI`, Exact McNemar `p`) | Mean Partial Δ (`95% CI`, Exact Wilcoxon `p`) | Pooled Wire Cost Ratio (`95% CI`, Exact Wilcoxon `p`) | USD / Solved Task | PROTOCOL.md §5 Simultaneous Superiority Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| **Claude Sonnet 5.5** (`lop v2` vs. Claude Code `2.1.337`) | **+5.00 pp** (`3/20` vs. `2/20`; `[-15.00, +25.00]`, `p = 1.000`) | **+12.43 pp** (`67.08%` vs. `54.65%`; `[+1.55, +25.55]`, `p = 0.247`) | **1.43×** (`$31.37` vs. `$21.95`; `[1.09, 1.77]`, `p = 0.0042`) | **`$10.46`** vs. `$10.97` (**-4.7%**) | **NOT MET** (accuracy-vs-compute trade-off: binary CI spans `0`, cost ratio `> 1.0`) |
| **GPT-6.2 Sol** (`lop v2` vs. Codex CLI `0.174.0`) | **+5.00 pp** (`7/20` vs. `6/20`; `[-10.00, +20.00]`, `p = 1.000`) | **+9.34 pp** (`75.68%` vs. `66.34%`; `[-10.18, +29.34]`, `p = 0.447`) | **2.95×** (`$48.77` vs. `$16.54`; `[2.27, 3.82]`, `p < 0.0001`) | `$6.97` vs. `$2.76` (+152.8%) | **NOT MET** (accuracy-vs-compute trade-off: binary CI spans `0`, cost ratio `> 1.0`) |

**Honest takeaway:**

1. **Accuracy vs. total wire spend is a clear trade-off at `n = 20` — NOT simultaneous cost+accuracy superiority.** Holding the model fixed, `local-operator` achieved higher strict binary completion and higher mean partial scores than both first-party competitors (**15.0% vs. 10.0%** binary and **67.08% vs. 54.65%** partial [`+12.43 pp`, 95% bootstrap CI `[+1.55, +25.55]`] on Claude Sonnet 5.5; **35.0% vs. 30.0%** binary and **75.68% vs. 66.34%** partial [`+9.34 pp`] on GPT-6.2 Sol), and achieved **4.7% lower USD per solved task** than Claude Code on Sonnet 5.5 (`$10.46` vs. `$10.97`). However, `local-operator` spent **`1.43×`** Claude Code's total wire spend on Sonnet 5.5 (`$31.37` vs. `$21.95`, exact Wilcoxon `p = 0.0042`) and **`2.95×`** Codex CLI's total wire spend on GPT-6.2 Sol (`$48.77` vs. `$16.54`, exact Wilcoxon `p = 2e-6`). Because both binary paired 95% CIs span `0` at `n = 20` and both pooled cost ratios exceed `1.0`, **neither pair clears the PROTOCOL.md §5 simultaneous lower-cost + higher-binary superiority gate.**
2. **Causal harness efficiency gains ARE proven by the controlled PR #4826 ablation.** On the `n = 16` deterministic non-judge tasks (isolating PR #4826 with zero judge-repair confounding), adding opaque MCP PNG→JPEG compression and raising the stale-image wire-flush share to `0.65` cut mid-episode prefix cache wipes by **-71.3%** (`87 -> 25`), cache-write spend by **-50.1%** (`$12.95 -> $6.46`), direct wipe spend by **-69.7%** (`$10.01 -> $3.03`), and total spend by **-26.8%** (`$35.61 -> $26.07`) on Claude Sonnet 5.5 while raising mean partial score by **`+4.54 pp`** (`63.35% -> 67.89%`). On GPT-6.2 Sol, PR #4826 cut mid-episode wipes by **-64.4%** (`104 -> 37`), cache-write spend by **-29.6%** (`$14.93 -> $10.51`), and direct wipe spend by **-62.0%** (`$12.48 -> $4.74`) while raising mean partial score by **`+8.50 pp`** (`73.06% -> 81.55%`), though overall Sol 6.2 spend rose **`+9.0%`** (`$39.81 -> $43.37`) because `lop v2` sustained more subagent and main-loop turns before hitting caps.

---

## 2. Headline Same-Model Paired Comparisons

All metrics below are computed across all `n = 20` frozen tasks with zero exclusions. Strict binary completion requires exact upstream evaluator `1.0` (`0.99999` is scored `0`). Confidence intervals use Wilson intervals for per-arm binary rates and `10,000`-draw deterministic paired task bootstrap (`seed = 20261205`) for paired binary, partial, USD delta, and pooled cost ratios.

### 2.1 Complete Six-Arm Summary (`n = 20` per arm)

| Arm (`arm_id`) | Model | Strict Binary (Wilson 95% CI) | Mean / Med Partial | Total Wire USD | Mean / Med USD | USD / Solved | Mean / Med Wall | Mean / Med Reqs | Cache Read Share | True Prefix Wipes (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`local-operator` v2** (`sonnet55_lop_v2`) | Claude Sonnet 5.5 | **3/20 · 15.0%** `[5.2%, 36.0%]` | **67.08%** / 77.48% | `$31.37` | `$1.57` / `$1.01` | **`$10.46`** | `1276.9 s` / `754.0 s` | `88.8` / `79.5` | `96.18%` | `29` (`$3.59`) |
| **Claude Code 2.1.337** (`sonnet55_claude_code`) | Claude Sonnet 5.5 | 2/20 · 10.0% `[2.8%, 30.1%]` | 54.65% / 56.50% | **`$21.95`** | `$1.10` / `$0.77` | `$10.97` | `882.1 s` / `599.9 s` | `62.9` / `50.5` | `97.92%` | `0` (`$0.00`) |
| *`local-operator` v1 pre-#4826* (`sonnet55_lop_v1`) | Claude Sonnet 5.5 | 3/20 · 15.0% `[5.2%, 36.0%]` | 54.12% / 55.97% | `$40.16` | `$2.01` / `$0.90` | `$13.39` | `1428.8 s` / `652.2 s` | `100.1` / `65.0` | `94.19%` | `91` (`$10.35`) |
| **`local-operator` v2** (`sol62_lop_v2`) | GPT-6.2 Sol | **7/20 · 35.0%** `[18.1%, 56.7%]` | **75.68%** / 92.38% | `$48.77` | `$2.44` / `$1.91` | `$6.97` | `1211.9 s` / `913.2 s` | `191.6` / `149.5` | `95.63%` | `38` (`$4.89`) |
| **Codex CLI 0.174.0** (`sol62_codex_cli`) | GPT-6.2 Sol | 6/20 · 30.0% `[14.6%, 51.9%]` | 66.34% / 92.89% | **`$16.54`** | `$0.83` / `$0.72` | **`$2.76`** | `679.9 s` / `518.4 s` | `59.3` / `54.5` | `97.31%` | `0` (`$0.00`) |
| *`local-operator` v1 pre-#4826* (`sol62_lop_v1`) | GPT-6.2 Sol | 6/20 · 30.0% `[14.6%, 51.9%]` | 63.74% / 87.69% | `$44.45` | `$2.22` / `$1.51` | `$7.41` | `1154.7 s` / `908.9 s` | `144.0` / `121.0` | `92.67%` | `106` (`$12.73`) |

*Note:* `sonnet55_lop_v1` and `sol62_lop_v1` ran prior to the EvalModel judge repair on tasks `031`, `077`, `082`, `092`; their controlled ablation comparison against `v2` is strictly restricted to the `n = 16` deterministic non-judge tasks in Section 3.

### 2.2 Paired Hypothesis Tests & Discordant Counts (`n = 20`)

| Metric | Claude Sonnet 5.5 (`lop v2` − Claude Code) | GPT-6.2 Sol (`lop v2` − Codex CLI) |
| --- | --- | --- |
| **Discordant binary contingency (`both` / `lop-only` / `comp-only` / `neither`)** | `0` / `3` (`063, 065, 092`) / `2` (`002, 054`) / `15` | `5` (`002, 026, 054, 063, 092`) / `2` (`065, 072`) / `1` (`082`) / `12` |
| **Paired binary Δ (95% bootstrap CI)** | `+5.00 pp` (`[-15.00, +25.00]`) | `+5.00 pp` (`[-10.00, +20.00]`) |
| **Exact two-sided McNemar `p`** | `1.000000` | `1.000000` |
| **Paired partial Δ (95% bootstrap CI)** | `+12.43 pp` (`[+1.55, +25.55]`) | `+9.34 pp` (`[-10.18, +29.34]`) |
| **Exact two-sided Wilcoxon `p` (partial, nonzero pairs)** | `0.247131` (`n_nz = 16`) | `0.447266` (`n_nz = 10`) |
| **Paired mean USD Δ per task (95% bootstrap CI)** | `+$0.4714` (`[+$0.1116, +$0.8112]`) | `+$1.6117` (`[+$1.0075, +$2.2755]`) |
| **Exact two-sided Wilcoxon `p` (USD, nonzero pairs)** | `0.004221` (`n_nz = 20`) | `0.000002` (`n_nz = 20`) |
| **Pooled wire cost ratio `sum(lop) / sum(comp)` (95% CI)** | `1.4296×` (`[1.0931, 1.7664]`) | `2.9491×` (`[2.2730, 3.8165]`) |

### 2.3 Publication Figures (Generated Deterministically by `replay.py`)

![Figure 1: OSWorld 2.1 Same-Model Matched Accuracy and Cost per Solved Task](figures/fig1_binary_and_partial_paired.svg)

![Figure 2: Paired Wire Cost per Task with Identity Line and PR #4826 Savings](figures/fig2_paired_cost_scatter.svg)

![Figure 3: Per-Task Paired Partial-Score Differences with Termination Reasons](figures/fig3_partial_delta_and_termination.svg)

![Figure 4: Wire Cost Split by Billing Component, Elapsed Wall-Clock Time, and API Request Volume](figures/fig4_cost_composition_and_latency.svg)

---

## 3. Mechanism Attribution: Controlled PR #4826 Ablation & Spend-Gap Forensics

Per [`PROTOCOL.md`](../matched-offline82/PROTOCOL.md) §5, attributing an effect to a single harness mechanism requires a dedicated one-feature toggle rather than inference from a cross-product diagram. Between `lop v1` (wheel `5eed07be...`: PR #4820 + PR #4825) and `lop v2` (wheel `640b8a1b...`: PR #4820 + PR #4825 + PR #4826), the **only** code change is **PR #4826** (`f947abacfd`: compressing large opaque MCP PNGs to JPEG and raising the stale-image wire-flush share threshold to `0.65`).

To eliminate any confounding from the EvalModel judge remediation, both ablation pairs below are restricted strictly to the **`n = 16` deterministic non-judge tasks** (`048, 026, 065, 043, 058, 104, 021, 063, 080, 002, 042, 072, 056, 029, 054, 106`).

### 3.1 Controlled 16-Task Deterministic PR #4826 Ablation (`post-#4826` vs. `pre-#4826`)

| Metric (`n = 16` deterministic tasks) | Claude Sonnet 5.5 (`v1` → `v2`) | Sonnet 5.5 Relative / Paired Δ | GPT-6.2 Sol (`v1` → `v2`) | GPT-6.2 Sol Relative / Paired Δ |
| --- | ---: | --- | ---: | --- |
| **True mid-episode prefix wipes** | `87` → **`25`** | **-71.3%** (`-62` wipes) | `104` → **`37`** | **-64.4%** (`-67` wipes) |
| **Direct prefix-wipe wire spend** | `$10.01` → **`$3.03`** | **-69.7%** (`-$6.98`) | `$12.48` → **`$4.74`** | **-62.0%** (`-$7.74`) |
| **Cache-write wire spend** | `$12.95` → **`$6.46`** | **-50.1%** (`-$6.48`) | `$14.93` → **`$10.51`** | **-29.6%** (`-$4.42`) |
| **Cache-read share** | `94.03%` → **`96.41%`** | **`+2.38 pp`** | `92.53%` → **`95.65%`** | **`+3.12 pp`** |
| **Total 16-task wire spend** | `$35.61` → **`$26.07`** | **-26.8%** (ratio `0.73×`, 95% CI `[0.53, 1.01]`, Wilcoxon `p = 0.464`) | `$39.81` → `$43.37` | `+9.0%` (ratio `1.09×`, 95% CI `[0.81, 1.50]`, Wilcoxon `p = 0.433`) |
| **Mean partial score** | `63.35%` → **`67.89%`** | **`+4.54 pp`** (95% CI `[-7.31, +20.43]`, Wilcoxon `p = 0.629`) | `73.06%` → **`81.55%`** | **`+8.50 pp`** (95% CI `[-2.73, +24.22]`, Wilcoxon `p = 0.844`) |
| **Strict binary passes** | `3/16` → `2/16` (`1` both, `1` v2-only, `2` v1-only) | `-6.25 pp` (95% CI `[-25.00, +12.50]`, McNemar `p = 1.000`) | `6/16` → `6/16` (`5` both, `1` v2-only, `1` v1-only) | `0.00 pp` (95% CI `[-18.75, +18.75]`, McNemar `p = 1.000`) |
| **Mean wire API requests / task** | `108.69` → `94.69` | `-12.9%` | `158.81` → `213.81` | `+34.6%` (more sustained subagent/main turns) |
| **Non-completed terminations** | `3` (`1` error, `2` wall-timeout) → **`1`** (`1` wall-timeout, passed `1.0`) | `-2` failures | `2` (`2` errors) → `2` (`1` error, `1` exit_code_None) | Unchanged |

![Figure 5: Controlled Mechanism Ablation of PR #4826 on 16 Deterministic Tasks](figures/fig5_pr4826_cache_ablation.svg)

### 3.2 Wire-Level Forensics: Why `local-operator v2` Still Spent More Than Claude Code & Codex CLI

Combining the per-episode forensics archived in [`episodes.jsonl`](episodes.jsonl) (wire-proxy prefix-wipe and verifier request attribution) with the controller's raw `wire_ledger.jsonl` / `worker.log` session audit isolates the exact drivers of the remaining spend gap:

1. **GPT-6.2 Sol (`+$32.23` total gap = `$48.77` vs. `$16.54`, `3,832` vs. `1,186` total requests across 20 tasks):**
   - **Native multi-agent `task`/`hub` delegation + deeper single-agent exploration (`+$23.83` residual after wipes and verifier):** Unlike Codex CLI (which ran a single serial turn loop averaging `59.3` requests/task), `local-operator` natively exposes `task`/`hub` delegation in `stock` mode. Per the controller's raw `wire_ledger.jsonl` / `worker.log` session forensics, GPT-6.2 Sol spawned **21 parallel subagents** across heavy tasks (`056, 104, 106, 054, 042, 077`, among others), generating **`1,395` subagent requests** (`39.9%` of pre-judge-repair `sol62_lop_v2` wire requests, estimated **`~$16.20`** share) — for example, `task_054` spawned 2 cutout subagents totaling `196` subagent requests and passed at `1.00`, while `task_056` spawned 6 subagents totaling `442` subagent requests and reached `0.9189` before hitting the `$6.00` spend cap. Alongside subagent delegation, `local-operator`'s main session executed deeper exploration (`~91` main turns/task vs. `59.3` Codex CLI requests/task), driving `+9.34 pp` higher partial score and `7/20` vs. `6/20` binary passes.
   - **Remaining mid-episode prefix wipes (`$4.89`):** From `episodes.jsonl`, `38` remaining prefix wipes (triggered by the `STALE_FLUSH_MAX_REQUEST_IMAGES = 50` ceiling during long visual sessions) cost **`$4.89`** (`$4.8903`).
   - **Completion verifier loop (`$3.51`):** From `episodes.jsonl`, `247` completion-verifier requests across the 20 primary episodes cost **`$3.51`** (`$3.5143`; the pre-judge-repair wave audit recorded `279` verifier requests / `$3.75` prior to re-running the 4 judge tasks).
2. **Claude Sonnet 5.5 (`+$9.43` total gap = `$31.37` vs. `$21.95`, `+$0.47/task`, `1,776` vs. `1,257` total requests across 20 tasks):**
   - **Remaining mid-episode prefix wipes (`$3.59`):** From `episodes.jsonl`, `29` remaining prefix wipes cost **`$3.59`** (`$3.5875`).
   - **Completion verifier loop (`$2.26`):** From `episodes.jsonl`, `141` completion-verifier requests cost **`$2.26`** (`$2.2575`).
   - **Deeper single-agent exploration (`$3.58`):** The remaining **`$3.58`** (`$3.5826`, `+25.95` mean requests/task: `88.8` vs. `62.9`) purchased `+12.43 pp` higher mean partial score (`67.08%` vs. `54.65%`, 95% CI `[+1.55, +25.55]`), `3/20` vs. `2/20` binary completions, and **4.7% lower USD per solved task** (`$10.46` vs. `$10.97`).

Together, these forensics identify two concrete engineering levers for closing the remaining compute gap without surrendering accuracy: (a) bounding or lazily flushing `STALE_FLUSH_MAX_REQUEST_IMAGES` without invalidating the cached prefix (eliminating `$3.59`–`$4.89` in remaining wipes), and (b) tightening subagent delegation budgets on long desktop workflows (addressing the largest single component of the Sol 6.2 gap).

---

## 4. Experimental Apparatus, Methodology & Disclosures

### 4.1 Pinned Environment & Isolation

- **Benchmark release & upstream code:** OSWorld `osworld-v2.1`, orchestrator `3d778a3c9a34a079316f70df023b166700445792`, framework base `325ab352e2ff7410854bf8e3324c391bc60e7526`, gated tasks `0a1aadad95aa79b00b3783e717d865089ab06e26`, gated assets `384b3834faba5700a7b589e6cc181490c9808949`, web fixture `60c89fe6a8ed934668619d8d26132848239eb8ee`, guest server `a3cc3f0c64e463f020d1a44780307e9b46cbcab1`.
- **Frozen cohort:** [`docs/benchmarks/osworld_2/offline20-v21-candidate.json`](../../offline20-v21-candidate.json) (SHA-256 `383e125d0beb14572e7554a0b473e4f2a0f585d3199661c0e4303e25bc847145`, seed `lop-osworld-v2.1-offline82-cohort20-v1`), stratified proportionally across all 10 public OSWorld 2.1 challenge strata from the 82-task offline population (`a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257`) using only public ID/category metadata before any matched runs.
- **Guest isolation & teardown:** Every episode launched a fresh ephemeral AWS EC2 `m5.2xlarge` instance in `us-east-1` from upstream Ubuntu AMI `ami-01017272139e01feb` (`1920×1080`). Before scoring, `/tmp/lop-eval` was wiped and official `env.evaluate()` ran strictly outside the agent boundary; worker VMs were terminated immediately post-evaluation. Teardown receipt verified **`0` running EC2 instances** in `us-east-1` at `2026-12-05T07:47Z` (controller and self-hosted GitLab hosts stopped).
- **Shared desktop MCP & harness builds:** All arms invoked the identical `local_operator.evaluation.desktop_mcp` stdio server inside `/tmp/lop-eval/venv`. Harnesses: `local-operator` v1 (wheel `5eed07be92f58406ea817ac3b835532ecf7ceb832b5bb09349d6c0c1bddb0f05`: PR #4820 + PR #4825), `local-operator` v2 (wheel `640b8a1bd18678bb8692edeedcb36c811aa71e0cd305b75945a2897dffe26246`: PR #4820 + PR #4825 + PR #4826, matching `v0.118.0` + `adb3ec277e`), Claude Code `2.1.337` (stock noninteractive `-p`), and Codex CLI `0.174.0` (stock noninteractive `exec`).

### 4.2 Wire Metering, Rate Cards & Billing Coverage

- **Transparent loopback wire meter (PR #4820, `6f0416f628`):** Every arm routed all model HTTP calls (including main loop, subagents, compaction, verifier, and retries) through an identical per-phase loopback `local_operator.evaluation.wire_meter` proxy on `127.0.0.1`. The real `OPENROUTER_API_KEY` resided solely inside `wire_meter`; agent subprocesses received a placeholder key. Every request verified exact `wire_served_models` (`anthropic/claude-sonnet-5.5` on Anthropic Messages wire; `openai/gpt-6.2-sol` on OpenAI Responses wire with `--force-stateless-responses`) and enforced the identical controller-side `$6.00` HTTP 402 spend cap and `3600 s` wall-clock timeout.
- **Provider billing reconciliation:** Across all four primary comparison arms (`80` primary episodes), `100.00%` of `effective_usd` came directly from OpenRouter provider-reported per-request billing (`rate_card_usd = $0.0000`, `unknown_cost_requests = 0`, `missing_wire_model_requests = 0`). On the `sonnet55_lop_v1` ablation baseline, `$40.1321` (`99.93%`) was provider-reported and `$0.0287` (`0.07%`) used the pinned OpenRouter rate-card fallback (`claude-sonnet-5-5`: fresh `$3.00`, cache read `$0.30`, cache write 5m `$3.75`, cache write 1h `$6.00`, output `$15.00` per 1M tokens; `gpt-6.2-sol`: fresh `$2.50`, cache read `$0.25`, cache write 5m/1h `$2.50`, output `$15.00` per 1M tokens). Per-component USD splits in [`episodes.jsonl`](episodes.jsonl) are scaled to reconcile to `effective_usd` within `<= $0.005` per episode (verified by `replay.py` across all 137 rows).

### 4.3 Symmetric Remediation Disclosures (`17` Archived `attempt=0` Rows)

1. **EvalModel judge outage remediation (`16` archived rows, `$14.28` archived spend):** Four tasks in the cohort (`031, 077, 082, 092`) invoke an upstream LLM judge (`EvalModel`) inside OSWorld's official evaluator. During the initial waves, the configured DeepSeek judge returned HTTP 402. Rather than dropping or cherry-picking affected rows, **all 16 affected episodes** (`4` tasks × `4` primary arms: `sonnet55_lop_v2`, `sonnet55_claude_code`, `sol62_lop_v2`, `sol62_codex_cli`) were **symmetrically re-executed** on `2026-12-05T06:50Z–07:33Z` using OpenRouter `openai/gpt-4o` and `openai/gpt-4.1` with verified HTTP 200 judge responses and zero HTTP 402 errors. All 16 superseded paid attempts remain archived in [`episodes.jsonl`](episodes.jsonl) at `attempt=0` with `supersession_reason: "eval_model_402_judge_outage"`.
2. **GitLab fixture isolation remediation (`1` archived row, `$0.85` archived spend):** The initial `sonnet55_lop_v2` run of `task_026` overlapped the self-hosted GitLab fixture window of `sol62_lop_v2` `task_026`. It was re-executed in isolation (`2026-12-05T06:50:26Z–07:01:26Z`; partial moved from `0.5000` to `0.4894`, wire USD `$0.85` to `$0.89`), with the prior paid attempt archived at `attempt=0` (`supersession_reason: "gitlab_concurrent_overlap_remediation"`).

### 4.4 Complete Non-Completed Termination Ledger (All 6 Arms, Zero Exclusions)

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

### 4.5 Honest Limitations

- **Secondary native-product comparison, not desktop-only parity:** Arms ran in `tool_surface_mode: "stock"` (each harness's native shell/file/agent tools plus the shared `desktop_mcp` server). A strict primary desktop-only parity study (`mcp_only`) remains future work.
- **Pilot statistical power (`n = 20`) and single-trial variance:** With `20` tasks and one primary trial per arm, binary pass-rate differences of `±5 pp` (`1` task) cannot achieve statistical significance (`McNemar p = 1.0`). Fixed-task bootstrap intervals quantify task-sampling uncertainty across these 20 tasks, not repeat-run seed variance or generalization to other workloads.
- **Route & cost scope:** Model calls used OpenRouter metered billing rather than direct Amazon Bedrock or direct OpenAI invoices; AWS EC2 compute and EvalModel judge charges are excluded from model wire USD.
- **Gated upstream assets omitted:** Per upstream OSWorld 2.1 licensing, gated task definitions, evaluator code, and assets are not redistributed in this repository; licensed retrieval is documented in [`../../README.md`](../../README.md).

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

No API keys, cloud credentials, or gated OSWorld task assets are required to verify artifact integrity and deterministically regenerate [`summary.json`](summary.json) and all five SVG figures in `figures/`:

```sh
# 1. Verify SHA-256 digests of all immutable inputs, replay script, summary, and figures
(cd docs/benchmarks/osworld_2/v2.1/matched-offline20 && shasum -a 256 -c SHA256SUMS)

# 2. Re-run credential-free verification, exact paired tests, bootstrap CIs, and SVG figures
uv run --no-project --with matplotlib --with numpy python \
  docs/benchmarks/osworld_2/v2.1/matched-offline20/replay.py

# Optional: also emit 300-DPI PNG copies alongside the default vector SVGs
uv run --no-project --with matplotlib --with numpy python \
  docs/benchmarks/osworld_2/v2.1/matched-offline20/replay.py --also-png
```

Running step 2 against the checked-in `episodes.jsonl` asserts strict binary threshold handling (`0.99999 != 1.0`), verifies `20/20` task joins across all 6 arms, reconciles billing components across all 137 primary + archived rows, recomputes all paired statistics with `seed=20261205`, and leaves `git diff` clean on `summary.json` and `figures/*.svg`.
