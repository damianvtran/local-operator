# OSWorld 2.1 Offline-82 (Gen 7, `K = 3`): Pre-Registered Same-Model Matched Evaluation

**At a glance — Verdict & Headline Numbers (`local-operator 0.122.22` vs. Claude Code `2.1.337` & Codex CLI `0.174.0`, `984` episodes / `492` matched pairs, judge/sim `claude-sonnet-4.6`):**

- **Conclusive cost reduction (all 4 primary cost endpoints pass OBF `K = 3` + Bonferroni `×2`):** **`−13.5%`** on Claude Sonnet 5.5 (`R = 0.8647×`, `cPerm p = 0.0088 **`, `cWilc p = 4.50e-4 ***`, `70.7%` tasks cheaper) and **`−32.8%`** on GPT-6.2 Sol (`R = 0.6724×`, `cPerm p = 1.00e-5 ***`, `cWilc p = 5.52e-13 ***`, **`93.9%`** tasks cheaper); replicates on strictly held-out `unexposed-62` (`−11.5%` / `−36.3%`, `96.8%` Sol tasks cheaper) and across **`6/6` independent 82-task blocks**. Combined wire spend dropped **`−21.6%`** (`$360.07` vs. `$459.25`, `p = 1.00e-5 ***`; `$/pass −20.4%`).
- **Accuracy & honest claim-gate verdict:** Strict binary completion (`exact 1.0`) finished at **statistical parity** (`38.2%` vs. `39.0%`, `−0.81 pp`, `p = 0.895 ns` on Sonnet; `40.7%` vs. `41.1%`, `−0.41 pp`, `p = 1.000 ns` on Sol). Mean partial checkpoint scores favored `local-operator` on both models (`+4.22 pp`, `p = 0.067 ns` Sonnet; `+2.12 pp`, `p = 0.341 ns` Sol) and reached `p < 0.0445` under secondary cross-model pooling (`unexposed-62`: `+3.94 pp *`; `all-scored`: `+3.13 pp *`). Because binary completion landed at parity, **neither model individually clears the strict [`PROTOCOL.md §5`](PROTOCOL.md) simultaneous binary `> 0` AND cost `< 1` conjunction gate**.
- **Clean execution & full reproducibility:** `0` `local-operator` wall timeouts (vs. `7` peer timeouts), `0` proxy HTTP 400 cap rejections (`256 MiB` symmetric proxy), `0` spend-cap refusals, and `50,781 / 50,781` `provider_reported` priced requests (`$819.32` agent wire spend). Every number and SVG figure is deterministically reproduced from [`episodes.jsonl`](episodes.jsonl) via credential-free [`replay.py`](replay.py) into [`summary.json`](summary.json) (provenance, pre-reg SHA-256 `cfc40fc8...`, Block 2/3 triggers `003b97ed...` / `6e399df7...`, closed Gen 1–6 & Gen 8 ledger, and zero-instance AWS teardown receipt in [`run_identity.json`](run_identity.json)).

Governing specification: [`PROTOCOL.md`](PROTOCOL.md). Archived prior Gen 1 `K = 2` study (`v0.118.13`, Dec 6, 2026): [`../matched-offline82-gen1-v0.118.13/README.md`](../matched-offline82-gen1-v0.118.13/README.md). Historical exploratory 20-task pilot (Dec 5, 2026): [`../matched-offline20/README.md`](../matched-offline20/README.md). Separate non-matched multi-model baseline: [`../../RESULTS_V21_OFFLINE82_2026_12.md`](../../RESULTS_V21_OFFLINE82_2026_12.md).

---

## 1. Executive Summary & Claim-Gate Verdict

Following the Gen 1 `K = 2` study (`v0.118.13`, archived separately at [`matched-offline82-gen1-v0.118.13`](../matched-offline82-gen1-v0.118.13/README.md), where per-task Wilcoxon cost was significant on both models but pooled-sum spend ratios `0.902×` / `0.928×` remained `ns` and 11 competitor HTTP 400s came from the 64 MiB proxy cap), **13 generalizable runtime harness PRs** (`#4925`, `#4926`, `#4927`, `#4941`, `#4953`, `#4959`, `#4961`, `#4963`, `#4976`, `#4998`, `#5014`, `#5047`, `#5177` — zero OSWorld task special-casing) were merged to `main` and frozen into an immutable wheel (`local-operator==0.122.22`, commit `f207ccc046c34d1b3bad78ec95a8d75bc2c93b4d`, SHA-256 `77400d91...`). Key generalizable changes include single-round warm-cache completion auditing (`warm_audit_rounds=1`, `verifier_rounds=0`, expanded pending-submission/payment caveat checks with guards), a 10-minute mid-budget convergence steer (`convergence_steer_lead_s=600`), route-scoped vision promotion, host-code-only sandbox delete guards, repeated-line collapsing, and raising the symmetric loopback `wire_meter` request-body cap to `256 MiB` across all arms.

We then executed the full **82-task `osworld-v2.1` offline split** (`26` online-only tasks out of scope; `62` strictly unexposed held-out tasks never inspected during Gen 2–8 development or between blocks, plus the `20` exposed dev cohort tasks reported separately) across **three independent, interleaved, 41/41 counterbalanced blocks (`K = 3`)** comparing `local-operator 0.122.22` against **Claude Code `2.1.337`** (same `anthropic/claude-sonnet-5.5` model) and **Codex CLI `0.174.0`** (same `openai/gpt-6.2-sol` model) under identical budgets (`wall_s = 3600`, `max_usd = $8.00`, `reasoning_effort = high`), identical pinned `desktop_mcp` server, identical `m5.2xlarge` Ubuntu guest snapshot (`ami-01017272139e01feb`), and OSWorld 2.1's official judge and user-simulator model (**`anthropic/claude-sonnet-4.6`**).

- **Scope classification:** Per [`PROTOCOL.md`](PROTOCOL.md), this is a **secondary native-product comparison** (`tool_surface_mode: "stock"`, retaining each product's native shell/file tooling beside the identical shared `desktop_mcp` binary), **not** an official XLANG leaderboard submission.
- **Zero pseudo-replication:** All pooled `K = 3` CIs and p-values resample or sign-flip **whole task clusters** (`G = 82` for `all-82`, `G = 62` for `unexposed-62`, `G = 20` for `exposed-20`), keeping all three replicate pairs of a task together.
- **Sequential stopping:** Under the pre-registered 3-stage O'Brien-Fleming (OBF) plan (`Look 1`: `p ≤ 0.00050` nominal / `0.00008` Bonf `×2`; `Look 2`: `p ≤ 0.01387` / `0.00534`; `Look 3` final: **`p ≤ 0.04452` nominal / `p ≤ 0.02292` Bonf `×2`**), early stopping required all 8 primary endpoints (4 per model) to cross the interim boundary. Neither Look 1 nor Look 2 crossed all 8 endpoints, so Block 2 and Block 3 executed with zero code, prompt, or hyperparameter changes and zero inspection of `unexposed-62`. Data collection stopped permanently at pre-registered `K_max = 3`.
  - *Exact trivariate-normal OBF check:* Pre-registered z-boundaries `[3.4800, 2.4607, 2.0092]` yield exact cumulative Type I error **`0.049366 ≤ 0.05`** (nominal), and `[3.9400, 2.7860, 2.2748]` yield exact per-model Type I error **`0.024811 ≤ 0.025`** (two-model union bound **`0.049622 ≤ 0.05`**) — strictly conservative with zero alpha inflation.

### Significance star legend & Bonferroni comparison rule

- **Stars (tables and figures):** `*` = `p < 0.05` · `**` = `p < 0.01` · `***` = `p < 0.001` · `ns` = `p ≥ 0.05` (two-sided **unadjusted** unless the column/token explicitly states `Bonf ×2` or `Holm`).
- **Final OBF `K = 3` boundaries (no double-Bonferroni):** For single-test / unadjusted inference, compare `p_raw ≤ 0.04452`. For two-model Bonferroni `×2` family-wise control (`p_bonf = min(1, 2 · p_raw)`), compare **`p_raw ≤ 0.02292`** — equivalently **`p_bonf ≤ 0.04584`** (never compare `p_bonf` against `0.02292`, which would apply `×4`).

### Pooled `K = 3` Headline Table (Pre-Registered Splits + Secondary Pooling, Task-Cluster Inference)

| Model Family (`lop 0.122.22` vs. Peer) | Cohort (`pairs / clusters`) | Strict Binary (`exact 1.0`) · Δ (`95% cBoot CI`) | Binary `cPerm p` (`Obuch. p`) | Mean Partial · Δ (`95% cBoot CI`) | Partial `cPerm p` (`cWilc p`) | Total Wire Cost · `R = sum(lop)/sum(peer)` (`95% cFieller CI`) | Cost `cPerm(Δ) p` (`Bonf ×2`) | Cost `cWilc p` (`Bonf ×2`) | Cheaper Pairs / Tasks | USD / Solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | **`all-82` ITT** (`246 / 82`) | 94/246 (38.2%) vs. 96/246 (39.0%) · −0.81 pp `[-6.50, +5.28]` | `0.895` `ns` (`0.789` `ns`) | **75.00%** vs. 70.78% · **+4.22 pp** `[-0.11, +8.76]` | `0.067` `ns` (`0.383` `ns`) | **$230.59** vs. $266.68 · **`0.8647×`** (`-13.5%`) **`[0.770, 0.965]`** | **`0.0088 **`** (**`0.0177 *`**) | **`4.50e-4 ***`** (**`9.00e-4 ***`**) | **159/246 (64.6%)** / **58/82 (70.7%)** | **$2.45** vs. $2.78 (`-11.7%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | `all-scored` (`241 / 81`) | 94/241 (39.0%) vs. 95/241 (39.4%) · −0.41 pp `[-6.22, +5.76]` | `1.000` `ns` (`0.891` `ns`) | **75.57%** vs. 71.83% · **+3.73 pp** `[-0.29, +7.80]` | `0.075` `ns` (`0.446` `ns`) | **$227.84** vs. $263.87 · **`0.8635×`** (`-13.7%`) **`[0.767, 0.964]`** | **`0.0089 **`** (**`0.0178 *`**) | **`6.75e-4 ***`** (**`0.0014 **`**) | **156/241 (64.7%)** / **57/81 (70.4%)** | **$2.42** vs. $2.78 (`-12.7%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | **`unexposed-62` ITT** (`186 / 62`) | 77/186 (41.4%) vs. 82/186 (44.1%) · −2.69 pp `[-9.14, +3.76]` | `0.509` `ns` (`0.398` `ns`) | **75.57%** vs. 71.10% · **+4.47 pp** `[-0.79, +10.33]` | `0.127` `ns` (`0.429` `ns`) | **$171.85** vs. $194.13 · **`0.8853×`** (`-11.5%`) **`[0.797, 0.982]`** | **`0.0216 *`** (**`0.0432 *`**) | **`0.0054 **`** (**`0.0108 *`**) | **118/186 (63.4%)** / **43/62 (69.4%)** | **$2.23** vs. $2.37 (`-5.7%`) |
| **Claude Sonnet 5.5** vs. Claude Code `2.1.337` | `exposed-20` ITT (`60 / 20`) | **17/60 (28.3%)** vs. 14/60 (23.3%) · **+5.00 pp** `[-10.00, +20.00]` | `0.687` `ns` (`0.513` `ns`) | **73.24%** vs. 69.79% · **+3.45 pp** `[-1.71, +9.46]` | `0.257` `ns` (`0.580` `ns`) | **$58.74** vs. $72.55 · **`0.8097×`** (`-19.0%`) `[0.536, 1.113]` | `0.195` `ns` (`0.389` `ns`) | **`0.0328 *`** (`0.0655` `ns`) | **41/60 (68.3%)** / **15/20 (75.0%)** | **$3.46** vs. $5.18 (`-33.3%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | **`all-82` ITT** (`246 / 82`) | 100/246 (40.7%) vs. 101/246 (41.1%) · −0.41 pp `[-4.88, +3.66]` | `1.000` `ns` (`0.847` `ns`) | **73.72%** vs. 71.60% · **+2.12 pp** `[-2.09, +6.36]` | `0.341` `ns` (`0.375` `ns`) | **$129.48** vs. $192.58 · **`0.6724×`** (`-32.8%`) **`[0.603, 0.751]`** | **`1.00e-5 ***`** (**`2.00e-5 ***`**) | **`5.52e-13 ***`** (**`1.10e-12 ***`**) | **215/246 (87.4%)** / **77/82 (93.9%)** | **$1.29** vs. $1.91 (`-32.1%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | `all-scored` (`243 / 81`) | 100/243 (41.2%) vs. 101/243 (41.6%) · −0.41 pp `[-4.53, +3.70]` | `1.000` `ns` (`0.847` `ns`) | **74.63%** vs. 72.10% · **+2.54 pp** `[-1.75, +6.81]` | `0.250` `ns` (`0.271` `ns`) | **$128.41** vs. $191.38 · **`0.6710×`** (`-32.9%`) **`[0.602, 0.750]`** | **`1.00e-5 ***`** (**`2.00e-5 ***`**) | **`7.99e-13 ***`** (**`1.60e-12 ***`**) | **213/243 (87.7%)** / **76/81 (93.8%)** | **$1.28** vs. $1.89 (`-32.2%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | **`unexposed-62` ITT** (`186 / 62`) | **78/186 (41.9%)** vs. 76/186 (40.9%) · **+1.08 pp** `[-2.69, +4.84]` | `0.793` `ns` (`0.593` `ns`) | **72.54%** vs. 69.13% · **+3.41 pp** `[-0.24, +7.46]` | `0.097` `ns` (`0.258` `ns`) | **$88.95** vs. $139.67 · **`0.6368×`** (`-36.3%`) **`[0.566, 0.728]`** | **`1.00e-5 ***`** (**`2.00e-5 ***`**) | **`9.28e-11 ***`** (**`1.86e-10 ***`**) | **165/186 (88.7%)** / **60/62 (96.8%)** | **$1.14** vs. $1.84 (`-37.9%`) |
| **GPT-6.2 Sol** vs. Codex CLI `0.174.0` | `exposed-20` ITT (`60 / 20`) | 22/60 (36.7%) vs. 25/60 (41.7%) · −5.00 pp `[-18.33, +5.00]` | `0.687` `ns` (`0.405` `ns`) | 77.38% vs. 79.27% · −1.90 pp `[-14.42, +9.80]` | `0.770` `ns` (`0.929` `ns`) | **$40.53** vs. $52.91 · **`0.7661×`** (`-23.4%`) **`[0.606, 0.902]`** | **`0.0015 **`** (**`0.0031 **`**) | **`5.86e-4 ***`** (**`0.0012 **`**) | **50/60 (83.3%)** / **17/20 (85.0%)** | **$1.84** vs. $2.12 (`-12.9%`) |
| *Cross-Model Pooled‡* *(secondary)* | **`all-82` ITT** (`492 / 82`) | 194/492 (39.4%) vs. 197/492 (40.0%) · −0.61 pp `[-4.07, +2.85]` | `0.827` `ns` (`0.739` `ns`) | **74.36%** vs. 71.19% · **+3.17 pp** **`[+0.10, +6.39]`** | `0.054` `ns` (`0.052` `ns`) | **$360.07** vs. $459.25 · **`0.7840×`** (`-21.6%`) **`[0.715, 0.853]`** | **`1.00e-5 ***`** *(single)* | **`3.43e-10 ***`** *(single)* | **374/492 (76.0%)** / **71/82 (86.6%)** | **$1.86** vs. $2.33 (`-20.4%`) |
| *Cross-Model Pooled‡* *(secondary)* | `all-scored` (`484 / 82`) | 194/484 (40.1%) vs. 196/484 (40.5%) · −0.41 pp `[-4.03, +3.08]` | `0.911` `ns` (`0.821` `ns`) | **75.10%** vs. 71.97% · **+3.13 pp** **`[+0.36, +5.95]`** | **`0.030 *`** (**`0.037 *`**) | **$356.26** vs. $455.26 · **`0.7825×`** (`-21.7%`) **`[0.713, 0.852]`** | **`1.00e-5 ***`** *(single)* | **`6.96e-10 ***`** *(single)* | **369/484 (76.2%)** / **70/82 (85.4%)** | **$1.84** vs. $2.32 (`-20.9%`) |
| *Cross-Model Pooled‡* *(secondary)* | **`unexposed-62` ITT** (`372 / 62`) | 155/372 (41.7%) vs. 158/372 (42.5%) · −0.81 pp `[-4.57, +2.96]` | `0.781` `ns` (`0.674` `ns`) | **74.06%** vs. 70.11% · **+3.94 pp** **`[+0.46, +7.72]`** | **`0.038 *`** (`0.065` `ns`) | **$260.80** vs. $333.79 · **`0.7813×`** (`-21.9%`) **`[0.717, 0.850]`** | **`1.00e-5 ***`** *(single)* | **`5.97e-8 ***`** *(single)* | **283/372 (76.1%)** / **53/62 (85.5%)** | **$1.68** vs. $2.11 (`-20.4%`) |

*Note:* ‡Cross-model pooled rows are a **secondary** analysis (`PROTOCOL.md §4` specifies separate per-model primary tests).

### Strict `PROTOCOL.md §5` Claim-Gate Verdict (Honest Accounting)

- **Conclusively cleared BOTH OBF `K = 3` (`p_raw ≤ 0.04452`) AND two-model Bonferroni `×2` (`p_raw ≤ 0.02292`, equivalently `p_bonf ≤ 0.04584`):**
  1. **Pooled total wire spend ratio `R` AND per-task paired spend on BOTH models (`all-82` ITT):**
     - **Claude Sonnet 5.5 (`246` pairs):** `$230.59` vs. `$266.68` (**`R = 0.8647×`**, **`−13.5%`**, Fieller `[0.770, 0.965]`, **`cPerm(Δ) p_raw = 0.0088 **`**, `p_bonf = 0.0177`; **`cWilc p_raw = 4.50e-4 ***`**, `p_bonf = 9.00e-4`; **`58/82 = 70.7%`** of tasks cheaper; `$/pass $2.45` vs. `$2.78`, `−11.7%`).
     - **GPT-6.2 Sol (`246` pairs):** `$129.48` vs. `$192.58` (**`R = 0.6724×`**, **`−32.8%`**, Fieller `[0.603, 0.751]`, **`cPerm(Δ) p_raw = 1.00e-5 ***`**, `p_bonf = 2.00e-5`; **`cWilc p_raw = 5.52e-13 ***`**, `p_bonf = 1.10e-12`; **`77/82 = 93.9%`** of tasks cheaper; `$/pass $1.29` vs. `$1.91`, `−32.1%`).
  2. **Pooled total wire spend ratio `R` AND per-task paired spend on strictly held-out `unexposed-62` on BOTH models (`186` pairs each):**
     - **Claude Sonnet 5.5:** **`R = 0.8853×`** (`−11.5%`, Fieller `[0.797, 0.982]`, **`cPerm(Δ) p_raw = 0.0216 ≤ 0.02292`**, `p_bonf = 0.0432`; **`cWilc p_raw = 0.0054 **`**, `p_bonf = 0.0108`; `69.4%` tasks cheaper).
     - **GPT-6.2 Sol:** **`R = 0.6368×`** (`−36.3%`, Fieller `[0.566, 0.728]`, **`cPerm(Δ) p_raw = 1.00e-5 ***`**, `p_bonf = 2.00e-5`; **`cWilc p_raw = 9.28e-11 ***`**, `p_bonf = 1.86e-10`; **`60/62 = 96.8%`** of tasks cheaper; `$/pass $1.14` vs. `$1.84`, `−37.9%`).
  3. **Secondary cross-model pooled cost (`492` pairs = `984` episodes, `82` task clusters):** **`R = 0.7840×`** (`−21.6%`, Fieller `[0.715, 0.853]`, `cPerm p = 1.00e-5 ***`, `cWilc p = 3.43e-10 ***`, `86.6%` tasks cheaper, `$/pass $1.86` vs. `$2.33`, `−20.4%`).
- **Secondary / unadjusted accuracy signals:**
  - **Mean partial checkpoint score** favored `local-operator` on both models (`+4.22 pp` Sonnet `75.00% vs. 70.78%`, `cPerm p = 0.067 ns`; `+2.12 pp` Sol `73.72% vs. 71.60%`, `cPerm p = 0.341 ns`) and remained positive even under adversarial Manski worst-case bounds (`[+2.60, +5.04] pp` Sonnet, `[+1.31, +3.34] pp` Sol). Under secondary cross-model pooling, partial score crossed `p < 0.0445` on **`all-scored`** (`+3.13 pp [+0.36, +5.95]`, `cPerm p = 0.030 *`, `cWilc p = 0.037 *`) and strictly held-out **`unexposed-62` ITT** (`+3.94 pp [+0.46, +7.72]`, `cPerm p = 0.038 *`, `cWilc p = 0.065 ns`), and was borderline on `all-82` ITT (`+3.17 pp [+0.10, +6.39]`, `cWilc p = 0.052 ns`, `cPerm p = 0.054 ns`); GPT-6.2 Sol `unexposed-scored` also reached `cPerm p = 0.043 *` (`+3.99 pp`, `cWilc 0.161 ns`, not surviving Bonf `×2`).
- **Where the strict `PROTOCOL.md §5` per-model simultaneous superiority gate is NOT cleared:**
  - **Strict binary completion (`exact 1.0`) finished at statistical parity, not superiority:** `94/246 (38.2%)` vs. `96/246 (39.0%)` (`−0.81 pp`, `cPerm p = 0.895 ns`) on Sonnet 5.5, and `100/246 (40.7%)` vs. `101/246 (41.1%)` (`−0.41 pp`, `cPerm p = 1.000 ns`; `unexposed-62`: `+1.08 pp`, `78/186` vs. `76/186`) on GPT-6.2 Sol. Per-model partial deltas also did not cross `p < 0.05` individually (`p = 0.067` / `0.341`).
  - Therefore, **neither model individually clears the strict `PROTOCOL.md §5` conjunction gate requiring simultaneous binary lower bound `> 0` AND cost upper bound `< 1`**. The conclusively established result of Gen 7 (`K = 3`, `984` episodes) is **large, Bonferroni- and OBF-significant cost reduction on both frontier models (`−13.5%` Sonnet, `−32.8%` Sol, `−21.6%` combined) alongside matched strict binary accuracy (`−0.4` to `−0.8 pp`, `p ≥ 0.89`), consistently higher partial checkpoint scores (`+4.22 pp` / `+2.12 pp`; `+3.94 pp *` on cross-model `unexposed-62`), zero `local-operator` wall timeouts (vs. `7` peer timeouts), and zero proxy cap failures.**

---

## 2. Publication Figures (Deterministic Vector SVGs from `replay.py`)

![Figure 1 — OSWorld 2.1 Gen 7 K=3 accuracy: Sonnet 5.5 38.2% vs 39.0% (-0.8 pp, p=0.895 ns) and GPT-6.2 Sol 40.7% vs 41.1% (-0.4 pp, p=1.000 ns); mean partial +4.2 pp (p=0.067 ns) and +2.1 pp (p=0.341 ns); cohort forest plots with 95% cluster-bootstrap CIs showing significant cross-model partial gains on all-scored (+3.1 pp *) and unexposed-62 (+3.9 pp *).](figures/fig1_binary_and_partial_paired.svg)
*Figure 1. Strict binary completion (`exact 1.0`), mean partial checkpoint score, cost per solved task, and paired-effect forest plots across `all-82`, `all-scored`, `unexposed-62`, `exposed-20`, and secondary cross-model pooling (`95%` task-cluster bootstrap CIs).*

![Figure 2 — Log-log matched-pair wire cost scatter (all 246/246 pairs per model, axes $0.05-$10.00): Sonnet 5.5 $230.59 vs $266.68 (R=0.865x, cPerm p=0.0088 **, cWilc p=0.00045 ***, 70.7% tasks cheaper) and GPT-6.2 Sol $129.48 vs $192.58 (R=0.672x, cPerm p=1.0e-5 ***, cWilc p=5.5e-13 ***, 93.9% tasks cheaper; unexposed-62 R=0.637x ***).](figures/fig2_paired_cost_scatter.svg)
*Figure 2. Paired episode wire cost scatter on log-log axes from `$0.05` to `$10.00` (zero clipped pairs across all `246/246` pairs per family) with dedicated unobstructed summary cards confirming all 4 primary cost endpoints clear OBF `K = 3` and Bonferroni `×2`.*

![Figure 3 — Per-task 3-block mean partial-score delta waterfalls across all 82 tasks and episode termination breakdown across all 984 episodes (0 lop wall timeouts vs 7 peer wall timeouts; 0 failed exits, 0 cap hits, 0 proxy HTTP 400s).](figures/fig3_partial_delta_and_termination.svg)
*Figure 3. Three-block mean paired partial-score waterfalls (`A–B`, diamond anchors mark upstream eval exceptions `t025†`/`t040†`) and episode termination status across all `984` episodes (`C–D`: `244/246` and `243/246` `lop` completed with `0` wall timeouts vs. `4` Claude Code and `3` Codex wall timeouts).*

![Figure 4 — OpenRouter billing component decomposition (Sonnet $230.59 vs $266.68, Sol $129.48 vs $192.58), pooled cost ratio Fieller 95% CI forest plot (all primary & held-out cohorts strictly below 1.0x with ** / *** stars), active wall time (54.1 vs 54.3 h; 39.2 vs 42.5 h), and accepted API requests (13,216 vs 13,119; 10,764 vs 13,677).](figures/fig4_cost_composition_and_latency.svg)
*Figure 4. Exact OpenRouter wire billing composition (`A`), pooled cost ratio `R` with 95% task-cluster Fieller CIs (`B`), total active episode wall time (`C`), and accepted HTTP 200 requests, true prefix wipes, and `>272k` long-context calls (`D`).*

![Figure 5 — Cross-study cost-ratio progression from Dec 5 pilot (v0.118.0: 1.43x / 2.95x) to archived Gen 1 K=2 (v0.118.13: 0.90x ns / 0.93x ns) to Gen 7 K=3 (v0.122.22: 0.86x ** / 0.67x *** all-82; 0.89x * / 0.64x *** unexposed-62) and 6/6 independent full-82 block cost-ratio reproducibility.](figures/fig5_pilot_to_confirm_and_blocks.svg)
*Figure 5. Cross-study progression across separately archived runs (zero cross-generation pooling, Panel A) and `6/6` independent full-82 Gen 7 blocks finishing below `1.0×` with `cWilc p < 0.05` in every block (Panel B).*

---

## 3. Independent Block Reproducibility, Order Balance & Sensitivity Analyses

### 3.1 Per-Block Reproducibility (`6/6` Full-82 Blocks Below `1.0×` with Significant `cWilc`)

| Family | Block (`n = 82`, `41/41` order) | Binary `lop` vs. `peer` (`Δ pp`, exact McNemar `p`) | Discordant (`both / lop / peer / neither`) | Mean Partial `lop` vs. `peer` (`Δ pp`, `cPerm p` / `cWilc p`) | Wire Cost `lop` vs. `peer` (`R`, 95% Fieller CI) | Cost `cPerm(Δ) p` (`cWilc p`) | Cheaper Tasks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Claude Sonnet 5.5** | Block 1 (`confirm82g7`) | 32/82 (39.0%) vs. 33/82 (40.2%) (`−1.22 pp`, `1.000 ns`) | `28 / 4 / 5 / 45` | **75.81%** vs. 71.18% (`+4.63 pp`, `0.115` / `0.337 ns`) | **$77.56** vs. $98.79 (**`0.7850×`**, **`[0.681, 0.908]`**) | **`9.60e-4 ***`** (**`0.0019 **`**) | **55/82 (67.1%)** |
| **Claude Sonnet 5.5** | Block 2 (`confirm82g7b2`) | 30/82 (36.6%) vs. 33/82 (40.2%) (`−3.66 pp`, `0.549 ns`) | `26 / 4 / 7 / 45` | 72.78% vs. 72.80% (`−0.02 pp`, `0.995` / `0.877 ns`) | **$75.53** vs. $82.16 (**`0.9193×`**, `[0.770, 1.094]`) | `0.338 ns` (**`0.0274 *`**) | **51/82 (62.2%)** |
| **Claude Sonnet 5.5** | Block 3 (`confirm82g7b3`) | **32/82 (39.0%)** vs. 30/82 (36.6%) (`+2.44 pp`, `0.815 ns`) | `22 / 10 / 8 / 42` | **76.42%** vs. 68.35% (**`+8.07 pp`**, **`0.028 *`** / **`0.018 *`**) | **$77.51** vs. $85.72 (**`0.9042×`**, `[0.764, 1.061]`) | `0.215 ns` (**`0.0110 *`**) | **53/82 (64.6%)** |
| **GPT-6.2 Sol** | Block 1 (`confirm82g7`) | **35/82 (42.7%)** vs. 33/82 (40.2%) (`+2.44 pp`, `0.754 ns`) | `29 / 6 / 4 / 43` | **75.30%** vs. 70.82% (`+4.48 pp`, `0.205` / `0.229 ns`) | **$43.07** vs. $64.15 (**`0.6714×`**, **`[0.613, 0.735]`**) | **`1.00e-5 ***`** (**`1.72e-13 ***`**) | **75/82 (91.5%)** |
| **GPT-6.2 Sol** | Block 2 (`confirm82g7b2`) | 31/82 (37.8%) vs. 34/82 (41.5%) (`−3.66 pp`, `0.453 ns`) | `29 / 2 / 5 / 46` | 70.33% vs. 71.98% (`−1.65 pp`, `0.603` / `1.000 ns`) | **$44.23** vs. $64.37 (**`0.6871×`**, **`[0.594, 0.792]`**) | **`1.00e-5 ***`** (**`3.09e-9 ***`**) | **70/82 (85.4%)** |
| **GPT-6.2 Sol** | Block 3 (`confirm82g7b3`) | 34/82 (41.5%) vs. 34/82 (41.5%) (`+0.00 pp`, `1.000 ns`) | `30 / 4 / 4 / 44` | **75.53%** vs. 72.01% (`+3.52 pp`, `0.254` / `0.296 ns`) | **$42.18** vs. $64.06 (**`0.6585×`**, **`[0.570, 0.771]`**) | **`1.00e-5 ***`** (**`1.91e-11 ***`**) | **70/82 (85.4%)** |

Per-block breakdown on **strictly held-out `unexposed-62`** (`n = 62` tasks per block):
- **Claude Sonnet 5.5 (`unexposed-62`):**
  - Block 1: `$56.87` vs. `$74.67` (**`R = 0.7616×`**, `[0.645, 0.909]`, `cPerm p = 0.0020 **`, `cWilc p = 0.0043 **`, `41/62 = 66.1%` cheaper), binary `28/62` vs. `27/62` (`+1.61 pp`), partial `76.92%` vs. `71.42%` (`+5.51 pp`).
  - Block 2: `$57.03` vs. `$59.09` (`R = 0.9652×`, `[0.791, 1.186]`, `cPerm p = 0.724 ns`, `38/62 = 61.3%` cheaper), binary `24/62` vs. `29/62` (`−8.06 pp`), partial `72.91%` vs. `72.96%` (`−0.04 pp`).
  - Block 3: `$57.95` vs. `$60.37` (`R = 0.9600×`, `[0.824, 1.114]`, `cPerm p = 0.582 ns`, `39/62 = 62.9%` cheaper), binary `25/62` vs. `26/62` (`−1.61 pp`), partial `76.88%` vs. `68.92%` (`+7.96 pp`).
- **GPT-6.2 Sol (`unexposed-62`):**
  - Block 1: `$29.90` vs. `$44.96` (**`R = 0.6649×`**, `[0.596, 0.740]`, `cPerm p = 1.00e-5 ***`, `cWilc p = 2.44e-10 ***`, **`57/62 = 91.9%`** cheaper), binary `27/62` vs. `26/62` (`+1.61 pp`), partial `73.65%` vs. `69.47%` (`+4.18 pp`).
  - Block 2: `$30.31` vs. `$46.61` (**`R = 0.6503×`**, `[0.561, 0.769]`, `cPerm p = 1.00e-5 ***`, `cWilc p = 6.46e-8 ***`, **`53/62 = 85.5%`** cheaper), binary `23/62` vs. `25/62` (`−3.23 pp`), partial `68.60%` vs. `69.04%` (`−0.44 pp`).
  - Block 3: `$28.74` vs. `$48.09` (**`R = 0.5976×`**, `[0.510, 0.727]`, `cPerm p = 1.00e-5 ***`, `cWilc p = 1.69e-10 ***`, **`55/62 = 88.7%`** cheaper), binary **`28/62` vs. `25/62` (`+4.84 pp`)**, partial **`75.38%` vs. `68.89%` (`+6.50 pp`, `cPerm p = 0.033 *`)**.

### 3.2 Strict-Parity, All-Scored & Manski Bounds Sensitivity Analyses

| Split / Sensitivity (`K = 3`) | `n_pairs` | Binary Δ (`95% cBoot`; `cPerm p`) | Partial Δ (`95% cBoot`; `cPerm p`) | Cost `R` (`95% cFieller`; `cPerm(Δ) p`) | Cost `cWilc p` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Sonnet 5.5 · `all-82` ITT** (`eval-err = 0`) | `246` | `−0.81 pp` `[-6.50, +5.28]` (`0.895 ns`) | `+4.22 pp` `[-0.11, +8.76]` (`0.067 ns`) | **`0.8647×`** `[0.770, 0.965]` (**`0.0088 **`**) | **`4.50e-4 ***`** |
| **Sonnet 5.5 · Manski worst / best bounds** (`2 lop`, `4 cc` unscored) | `246` | `[-2.44, +0.00] pp` | **`[+2.60, +5.04] pp`** | *(all real wire USD)* | — |
| **Sonnet 5.5 · `all-scored` / `strict-parity`** *(same 241 pairs)* | `241` | `−0.41 pp` `[-6.22, +5.76]` (`1.000 ns`) | `+3.73 pp` `[-0.29, +7.80]` (`0.075 ns`) | **`0.8635×`** `[0.767, 0.964]` (**`0.0089 **`**) | **`6.75e-4 ***`** |
| **Sonnet 5.5 · `unexposed-scored` / `strict-parity`** | `181` | `−2.21 pp` `[-8.29, +3.87]` (`0.604 ns`) | `+3.83 pp` `[-1.23, +8.89]` (`0.149 ns`) | **`0.8839×`** `[0.794, 0.982]` (**`0.0225 *`**) | **`0.0082 **`** |
| **GPT-6.2 Sol · `all-82` ITT** (`eval-err = 0`) | `246` | `−0.41 pp` `[-4.88, +3.66]` (`1.000 ns`) | `+2.12 pp` `[-2.09, +6.36]` (`0.341 ns`) | **`0.6724×`** `[0.603, 0.751]` (**`1.00e-5 ***`**) | **`5.52e-13 ***`** |
| **GPT-6.2 Sol · Manski worst / best bounds** (`3 lop`, `2 codex` unscored) | `246` | `[-1.22, +0.81] pp` | **`[+1.31, +3.34] pp`** | *(all real wire USD)* | — |
| **GPT-6.2 Sol · `all-scored`** *(excl. 3 `t040` pairs)* | `243` | `−0.41 pp` `[-4.53, +3.70]` (`1.000 ns`) | `+2.54 pp` `[-1.75, +6.81]` (`0.250 ns`) | **`0.6710×`** `[0.602, 0.750]` (**`1.00e-5 ***`**) | **`7.99e-13 ***`** |
| **GPT-6.2 Sol · `strict-parity`** *(also excl. B3 `t079` unbilled SSE)* | `242` | `−0.41 pp` `[-4.94, +3.72]` (`1.000 ns`) | `+2.24 pp` `[-1.77, +6.26]` (`0.289 ns`) | **`0.6688×`** `[0.600, 0.747]` (**`1.00e-5 ***`**) | **`7.99e-13 ***`** |
| **GPT-6.2 Sol · `unexposed-scored`** | `183` | `+1.09 pp` `[-2.73, +5.46]` (`0.796 ns`) | **`+3.99 pp`** `[+0.45, +8.09]` (**`0.043 *`**) | **`0.6346×`** `[0.564, 0.726]` (**`1.00e-5 ***`**) | **`1.35e-10 ***`** |
| **GPT-6.2 Sol · `unexposed-strict-parity`** | `182` | `+1.10 pp` `[-2.75, +5.03]` (`0.795 ns`) | **`+3.60 pp`** `[+0.32, +7.19]` (`0.0453`†) | **`0.6313×`** `[0.561, 0.722]` (**`1.00e-5 ***`**) | **`1.35e-10 ***`** |
| **Cross-Model · `all-82` ITT** (`5 lop`, `6 peer` unscored) | `492` | `−0.61 pp` `[-4.07, +2.85]` (`0.827 ns`) | `+3.17 pp` `[+0.10, +6.39]` (`0.054 ns`) | **`0.7840×`** `[0.715, 0.853]` (**`1.00e-5 ***`**) | **`3.43e-10 ***`** |
| **Cross-Model · Manski worst / best bounds** | `492` | `[-1.83, +0.41] pp` | **`[+1.95, +4.19] pp`** | *(all real wire USD)* | — |
| **Cross-Model · `strict-parity`** | `483` | `−0.41 pp` `[-3.96, +3.12]` (`0.912 ns`) | **`+2.99 pp`** `[+0.27, +5.66]` (**`0.033 *`**) | **`0.7819×`** `[0.712, 0.852]` (**`1.00e-5 ***`**) | **`6.96e-10 ***`** |

*Note:* †`0.04525` is `< 0.05` fixed-sample, slightly above OBF `K = 3` final `0.04452`. With the symmetric `256 MiB` proxy cap, **0 proxy HTTP 400s** occurred on any arm, so no proxy-400 exclusion sensitivity is needed.

### 3.3 Counterbalanced Execution Order Check (`246` `lop`-first vs. `246` `peer`-first)

- **Sonnet 5.5:** `lop`-first (`n = 123`): binary **53 vs. 51** (`+1.63 pp`), partial **76.18% vs. 70.69%** (`+5.49 pp`), cost **$105.81 vs. $114.55 (`0.9237×`, `cPerm p = 0.421 ns`, `cWilc p = 0.260 ns`)**; `peer`-first (`n = 123`): binary 41 vs. 45 (`−3.25 pp`), partial **73.83% vs. 70.87%** (`+2.96 pp`), cost **$124.78 vs. $152.13 (`0.8202×`, `cPerm p = 3.00e-4 ***`, `cWilc p = 3.86e-4 ***`)**. (Because each 82-task block assigns 41 tasks `lop`-first and 41 `peer`-first independently, 56 tasks appear in both orders across the 3 blocks; within-task comparison shows no statistically significant order effect.)
- **GPT-6.2 Sol:** `lop`-first (`n = 123`): binary 55 vs. 56 (`−0.81 pp`), partial **76.02% vs. 72.55%** (`+3.46 pp`), cost **$61.96 vs. $92.04 (`0.6731×`, `cPerm p = 1.00e-5 ***`, `cWilc p = 1.60e-9 ***`)**; `peer`-first (`n = 123`): binary **45 vs. 45** (`+0.00 pp`), partial **71.42% vs. 70.65%** (`+0.77 pp`), cost **$67.52 vs. $100.53 (`0.6716×`, `cPerm p = 1.00e-5 ***`, `cWilc p = 1.69e-12 ***`)**.

### 3.4 Holm-Bonferroni & Bonferroni `×2` Adjusted p-Values (`pooled_all82_itt` / `pooled_unexposed62_itt`)

Bold indicates **`p_raw ≤ 0.04452`** (unadjusted column), **`p_bonf ≤ 0.04584`** (Bonferroni `×2` column, equivalent to `p_raw ≤ 0.02292`), or Holm step-down rejection under exact 3-stage OBF `K = 3` (step 1 compares `min(p_1, p_2) ≤ 0.02292`; if rejected, step 2 compares `max(p_1, p_2) ≤ 0.04452`, equivalently `p_holm ≤ 0.04452` — all four primary cost endpoints pass both steps). *Note:* Under paired arm-swaps (`a + b` invariant), `cPerm(log R)` is algebraically monotone-equivalent to `cPerm(Δ)`; tiny 4th-decimal differences reflect finite-sample Monte Carlo draws.

| Endpoint | Sonnet `all-82` Raw / Bonf / Holm | Sol `all-82` Raw / Bonf / Holm | Sonnet `unexp-62` Raw / Bonf / Holm | Sol `unexp-62` Raw / Bonf / Holm |
| :--- | ---: | ---: | ---: | ---: |
| Binary `cPerm` | `0.8950` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `0.5086` / `1.0000` / `1.0000` | `0.7931` / `1.0000` / `1.0000` |
| Binary `Obuchowski` | `0.7893` / `1.0000` / `1.0000` | `0.8474` / `1.0000` / `1.0000` | `0.3980` / `0.7960` / `0.7960` | `0.5930` / `1.0000` / `0.7960` |
| Partial `cPerm` | `0.0665` / `0.1331` / `0.1331` | `0.3410` / `0.6820` / `0.3410` | `0.1269` / `0.2539` / `0.1931` | `0.0966` / `0.1931` / `0.1931` |
| Partial `cWilc` | `0.3827` / `0.7655` / `0.7494` | `0.3747` / `0.7494` / `0.7494` | `0.4292` / `0.8585` / `0.5157` | `0.2578` / `0.5157` / `0.5157` |
| Cost `cPerm(Δ)` | **`0.0088`** / **`0.0177`** / **`0.0088`** | **`1.00e-5`** / **`2.00e-5`** / **`2.00e-5`** | **`0.0216`** / **`0.0432`** / **`0.0216`** | **`1.00e-5`** / **`2.00e-5`** / **`2.00e-5`** |
| Cost `cPerm(log R)` | **`0.0088`** / **`0.0176`** / **`0.0088`** | **`1.00e-5`** / **`2.00e-5`** / **`2.00e-5`** | **`0.0217`** / **`0.0434`** / **`0.0217`** | **`1.00e-5`** / **`2.00e-5`** / **`2.00e-5`** |
| Cost `cWilc` | **`4.50e-4`** / **`9.00e-4`** / **`4.50e-4`** | **`5.52e-13`** / **`1.10e-12`** / **`1.10e-12`** | **`0.0054`** / **`0.0108`** / **`0.0054`** | **`9.28e-11`** / **`1.86e-10`** / **`1.86e-10`** |

---

## 4. Exact Wire Billing Composition, Prefix Caching & Long-Context Mechanics

All **`50,781 / 50,781`** priced API requests reconcile to OpenRouter's `provider_reported_usd` with **max per-request absolute residual `5.55e-17`** in the full run's `wire_ledger.jsonl` (and **max episode-sum residual `8.88e-16`**, 1 ULP, in credential-free `episodes.jsonl` verification; zero rate-card fallback requests) at `$2.00` fresh input, `$0.10` cache read, `$2.50` 5m cache write, `$4.00` 1h cache write, and `$10.00` output per 1M tokens — plus exact per-request `>272,000` input-token long-context pricing on `openai/gpt-6.2-sol` (`$4.00` fresh, `$0.20` cache read, `$5.00` 5m cache write, `$15.00` output per 1M tokens).

| Arm (`246` episodes each) | Total Wire USD | Fresh Input | Cache Read (`%` share) | Cache Write 5m | Output + Thinking | Accepted Reqs (`ok`) | Proxy HTTP 400s | True Prefix Wipes (USD) | `>272k` Calls (Surcharge) | Active Wall Hours |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sonnet 5.5 · `lop 0.122.22`** | **$230.59** | $0.05 | **$93.11** (`97.49%`) | **$59.76** | **$77.67** | 13,216 | **0** | `33` ($3.54) | `0` ($0.00) | **54.13 h** |
| **Sonnet 5.5 · Claude Code `2.1.337`** | $266.68 | $0.08 | $118.10 (`97.71%`) | $69.10 | $79.39 | 13,119 | **0** | `13` ($3.16) | `0` ($0.00) | 54.34 h |
| **GPT-6.2 Sol · `lop 0.122.22`** | **$129.48** | **$0.24** | **$49.21** (`96.79%`) | **$40.47** | $39.55 | **10,764** | **0** | `8` ($0.75) | **`0`** ($0.00) | **39.15 h** |
| **GPT-6.2 Sol · Codex CLI `0.174.0`** | $192.58 | $1.12 | $93.86 (`97.44%`) | $59.36 | $38.23 | 13,677 | **0** | `1` ($0.18) | `61` (+$2.00) | 42.46 h |

- **Mechanistic drivers of the `−13.5%` (Sonnet) and `−32.8%` (Sol) wire-cost reductions:**
  - **Smaller live context & stale-image flushing:** `local-operator` cut cache-read spend by **`−21.2%`** on Sonnet (`$93.11` vs. `$118.10`) and **`−47.6%`** on Sol (`$49.21` vs. `$93.86`), and cut 5m cache-write spend by **`−13.5%`** on Sonnet (`$59.76` vs. `$69.10`) and **`−31.8%`** on Sol (`$40.47` vs. `$59.36`), while running a warm-cache completion audit on `246/246` (`100%`) episodes per model (`33` caveats detected on Sonnet, `11` on Sol).
  - **Fewer turns & zero `>272k` long-context surcharges on Sol:** `local-operator` completed Sol episodes in **`21.3%` fewer accepted API calls** (`10,764` vs. `13,677`) and **`7.8%` less wall time** (`39.15 h` vs. `42.46 h`), staying below `272,000` input tokens on every call (`0` long-context surcharges vs. `61` calls / `+$2.00` on Codex CLI; even excluding that `$2.00` surcharge, Sol `R = 0.6794×`).
  - **Prefix-cache stability on Sol:** True prefix wipes on `sol62/lop` fell from `56` (`$6.74`) across `164` episodes in archived Gen 1 to just **`8` (`$0.75`) across `246` episodes** in Gen 7.
  - **Why OSWorld savings (`−13.5%` / `−32.8%`) differ from `automation_pipeline` (`0.4864×`, `−51.4%`):** `automation_pipeline` measures short text/tool turns where static startup prefix overhead dominates (archived `v0.117.5` receipts; offline `--reverify` confirms receipt integrity without live API calls). Multi-turn visual desktop tasks carry substantial irreducible reasoning/output tokens (`33.7%` of Sonnet `lop` spend; `30.5%` of Sol `lop` spend).

---

## 5. Closed Prior Generations Study Ledger (Zero Cross-Generation Pooling)

Every generation between the Dec 5 exploratory pilot and this completed Gen 7 `K = 3` confirmation was pre-registered independently, kept `unexposed-62` **100% blinded** (zero unexposed task prompts, assets, screenshots, trajectories, or task-level scores inspected during Gen 2–8 development), and is archived separately without pooling a single episode across generations:

| Generation | Version / PRs | Split & Episodes | Disposition | Summary of Recorded Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Pilot** | `v0.118.0 + #4825` | `exposed-20` (`K = 1`, 80 eps) | Archived at [`../matched-offline20/`](../matched-offline20/README.md) (Dec 5) | Pre-optimization baseline: Sonnet `3/20` vs `2/20`, `R = 1.43×`; Sol `7/20` vs `6/20`, `R = 2.95×`. |
| **Gen 1** | `v0.118.13` (`#4853`–`#4892`) | `offline-82` (`K = 2`, 656 eps) | Archived intact at [`../matched-offline82-gen1-v0.118.13/`](../matched-offline82-gen1-v0.118.13/README.md) (Dec 6) | Sonnet `+6.71 pp` bin (`p=0.069 ns`), `R=0.902×` (`cPerm 0.155 ns`, `cWilc 0.0045 **`); Sol `+5.49 pp` bin (`p=0.092 ns`), `+4.03 pp` part (`0.013 *`), `R=0.928×` (`cPerm 0.403 ns`, `cWilc 2.24e-5 ***`). Contained 11 competitor HTTP 400s from 64 MiB proxy cap. |
| **Gen 2** | `v0.118.26` | `offline-82` (B1 only, 328 eps) | Look-1 futility stop (Dec 8; `aa530eeb...`) | Sol improved (`36v33`, `R=0.867× **`), but Sonnet regressed (`29v30`, `R=1.051×`) from noisy caveat triggers and verbose prompt rules. |
| **Gen 3** | `v0.118.29` | `offline-82` (B1 only, 328 eps) | Look-1 futility stop (Dec 9; `0ccc4799...`) | Regressed (`28v26` / `29v34`) after gating warm audit to caveats only and removing `todo`. |
| **Gen 4** | `v0.118.35` | `offline-82` (B1 only, 328 eps) | Look-1 futility stop (Dec 9; `50195c1f...`) | Sol hit `R=0.812× ***` but trailed on binary (`32v34`) and partial (`−1.85 pp`); Sonnet `29v30`, `R=0.943×`. |
| **Gen 5** | `v0.118.38` | `offline-82` (B1 only, 328 eps) | Look-1 futility stop (Dec 10; `6ee9d063...`) | Sol `R=0.831× ***` (unexp-62 part `+5.63 pp *`, `R=0.790× **`) but `31v33` bin; Sonnet `32v31`, `R=0.956×`. Diagnosed 6 generalizable headless sandbox/verifier bugs fixed in Gen 6–7. |
| **Gen 6** | `v0.118.43` (`#5047`) | `exposed-20` dev gate only (80 eps) | Never run on `unexposed-62` (Dec 10) | Eliminated sandbox/search/scratchpad blocks; `g6bdev20` proved unconditional cold verifier added `+$2.40–$2.45`/20 tasks with 60% `INCONCLUSIVE` verdicts, motivating Gen 7 warm-cache audit. |
| **Gen 7 (Active)** | **`v0.122.22`** (`#5177`) | **`offline-82` (`K = 3`, 984 eps)** | **Completed pre-registered `K_max = 3` (Dec 13; `cfc40fc8...`)** | **Canonical dataset in this directory (`episodes.jsonl`).** |
| **Gen 8** | `v0.122.32` (`#5199`) | `exposed-20` dev gate only (80 eps) | Never run on `unexposed-62` (Dec 13) | Tested tool-enforced warm audit on `exposed-20` (`g8dev20`: Sonnet `5v6` `R=0.912×`; Sol `6v7` `R=0.888×`); did not outperform Gen 7's `g7dev20` (`5v5` `R=0.752×`; `9v7` `R=0.859×`), so Gen 7 continued unchanged through Blocks 2–3. |

---

## 6. Separate Non-Agent Costs, Wire Audit & Protocol Disclosures

Per [`PROTOCOL.md`](PROTOCOL.md) §3, non-agent infrastructure costs are reported **separately** from the `$819.3228` agent model-token wire bill:
- **AWS EC2 worker compute (`m5.2xlarge` `us-east-1`, `$0.384/h` on-demand):** `190.08 h` (`$72.99`) equals `sum(finished_at_utc - started_at_utc)` and **already includes** per-episode guest setup and evaluation overhead (mean `111.4 s/ep`; agent-phase sum across `973/984` non-null phase rows is `159.97 h`). Adding a conservative `+3 min/episode` buffer (`+49.20 h`, `+$18.89`) for EC2 launch/termination outside episode timestamps gives an **upper estimate** of `239.28 h` (`$91.88`).
- **Controller (`lop-osworld-web`, `~12.9 h` active across Blocks 1–3) + GitLab fixture (`lop-osworld-gitlab-21`, `~7.3 h` across `task_026` in Blocks 1–3):** `~20.2 h` (`$7.76`). **Estimated total EC2 compute upper bound: `~$99.64`** (plus minor ephemeral EBS gp3 volume-hours, `~$3`).
- **Eval judge & user-simulator (`anthropic/claude-sonnet-4.6`):** Called directly by upstream `OSWorld-V2` on `17` judge tasks (`204` eval runs) and `5` user-sim tasks (`007, 024, 026, 034, 098`; `60` runs) outside the per-episode agent `wire_meter` proxy, so exact USD is not itemized in `episodes.jsonl` (`~$5–$12` typical direct OpenRouter spend).
- **Wire request audit across `50,782` HTTP calls:**
  - `50,776` `ok=True` HTTP 200 calls — **100% `provider_reported`** (`0` unknown-cost accepted calls).
  - `5` `ok=False` HTTP 200 disconnects / SSE errors (`2` `BrokenPipeError` at wall timeout on CC/Codex; `3` upstream `response.failed` SSE errors on 1 `lop` + 2 Codex) — **drained and `provider_reported` (`$0.8117` total, reconciled to `5.55e-17`)**.
  - `1` `ok=False` HTTP 200 rejected SSE call with `0` tokens / `0` charge (`confirm82g7b3-sol62`, `codex`, `task_079`, `seq=24`, `incomplete_sse_stream`) — retained in ITT & `all-scored`, excluded in `strict-parity`.
  - **`0` HTTP 400 proxy-cap rejections** (`256 MiB` symmetric wire_meter body cap) and **`0` HTTP 402 `$8.00` spend-cap refusals** across all `984` episodes.
- **Upstream evaluator exceptions (`11 / 984` episodes = `1.12%`, `8 / 492` pairs):** All 11 completed full agent execution with `100%` `provider_reported` billing: `task_025` (`Task025EvaluationError` unreadable PDF fields on Claude Code in B1/B2/B3) and `task_040` (`Task040EvaluationError: Unsupported formula function: INDEX/CHAR` on Sonnet `lop` B1/B3, CC B1, Sol `lop` B1–B3, Codex B2–B3).
- **Strict binary near-1.0 enforcement (`16` rows with `0.99 ≤ partial < 1.0`, all scored `binary = 0`):** Including four `0.99999` rows on `task_084` (`sonnet55` B1 & B3 on both arms).
- **Teardown verified (`2026-12-13T21:37:23Z`, `us-east-1`):** `0` running, pending, or stopping EC2 instances (`i-003b53c44b846fb3b` and `i-0f1ac08ef527e7821` both `stopped`).

---

## 7. Credential-Free Reproduction & Checksums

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

Add `--also-png` for 200-DPI raster inspection copies inside `$out/figures` (`SEED = 20261213`, `N_PERM = 100,000`, `svg.hashsalt = "osworld21-matched82-gen7-k3-v1"`).

Gated upstream OSWorld 2.1 task modules and assets remain excluded from this repository; follow [`../../../osworld_v2_adapter/README.md`](../../../osworld_v2_adapter/README.md) and [`../../../../docs/benchmarks/osworld_2/README.md`](../../../../docs/benchmarks/osworld_2/README.md) for licensed Hugging Face retrieval.
