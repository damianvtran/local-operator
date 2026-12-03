# Paired catalog extraction benchmark

In the [reference run](results/bedrock-sonnet-5-5-v0.117.5/), local-operator used **48.64% of Claude Code’s model-token cost** on 36 warm, paired extractions. Both returned all 36 records with perfect citation-verified quality. Local-operator cost less on every pair, but its median wall time was **2.00 seconds longer**.

![Total model-token cost by billing component, with pooled and per-stratum cost ratios.](figures/cost-overview.svg)

| Measured pairs (warmup excluded) | local-operator | Claude Code |
|---|---:|---:|
| Total model-token cost | $0.80597 | $1.65697 |
| Fresh input | $0.00063 | $0.00055 |
| Cache reads | $0.11602 | $0.12305 |
| Five-minute cache writes | $0.30844 | $1.18657 |
| One-hour cache writes | $0 | $0 |
| Output | $0.38089 | $0.34681 |
| First-call cache hits | 36/36 | 36/36 |
| Model turns | 108 | 124 |
| Median wall time | 9.33 s | 7.33 s |
| Completed and schema-valid | 36/36 | 36/36 |
| Accuracy / grounded factual fill | 100% / 100% | 100% / 100% |
| Hallucinations / ungrounded drops / fabricated dates | 0 / 0 / 0 | 0 / 0 / 0 |

Five-minute cache-write cost was **74.0% lower**. The overall ratio of sums was **0.4864×**, with one-sided 95% upper bounds of **0.4969×** (paired Fieller) and **0.4960×** (10,000-draw paired bootstrap). The half-cost threshold applies to the pooled workload, not to every stratum.

| Stratum | Pairs | local-operator | Claude Code | Cost ratio |
|---|---:|---:|---:|---:|
| Active OSS | 12 | $0.32695 | $0.63657 | 0.5136× |
| Legacy/archived | 12 | $0.27330 | $0.54722 | 0.4994× |
| Commercial/sparse | 12 | $0.20572 | $0.47319 | 0.4348× |

![Each paired extraction costs less with local-operator, despite a higher median wall time.](figures/paired-records.svg)

**Run identity.** local-operator 0.117.5 at base `0ae01e82fe66`, Claude Code 2.1.329, AWS Bedrock `ca-central-1`, `ca.anthropic.claude-sonnet-5-5`, medium effort, `structured_output: false`. The prompt and two-tool catalog surface were shared. Rates in USD per million tokens: fresh input 2.20, cache read 0.11, five-minute write 2.75, one-hour write 4.40, output 11.00. Including both warmup executions, repriced model spend was **$2.57**. Corpus SHA-256: `59b299b6cc56e81f01ba4db46d341552b9f30447d3b7beb94b5b518c076cf00d`; prompt prefix SHA-256: `273f6d193a9868d8d0162154b13fe92a859296ba0677551013f118f7c513c8f4`.

**Verify without a model, credentials, or Claude Code:**

```sh
python -m benchmarks.automation_pipeline.run --reverify \
  benchmarks/automation_pipeline/results/bedrock-sonnet-5-5-v0.117.5

# Regenerate the figures from those receipts, then check their exact bytes.
python -m benchmarks.automation_pipeline.charts
python -m benchmarks.automation_pipeline.charts --check
```

Replay checks the manifest, current corpus and prompts, record order, audit-grounded scores, token prices, and all pooled and per-stratum statistics against the archived receipts. `runner_sha256` identifies the measurement-time runner: it must agree across archived records, not with the current runner, which now includes replay. Checksums detect changed files; they are not a provider signature or independent proof of the original traffic.

## Reproduce

From the root of the same local-operator source checkout, use its Python 3.12+ environment. The corpus, service, scorer, statistics and dry-run clients use the standard library. Live runs also require that interpreter to have local-operator's runtime dependencies, and an installed `claude` executable supporting stream-json, partial messages and strict MCP configuration. `--lop-python` selects the SDK interpreter; `--claude-bin` selects the CLI. Use a clean temporary directory outside any checkout. Choose a new output directory per run.

```sh
python -m benchmarks.automation_pipeline.run --dry-run --limit 6 --out ../catalog-offline
(cd ../catalog-offline && shasum -a 256 -c SHA256SUMS)
```

**Pin and check the reference treatments before spending.** The measurement used released local-operator 0.117.5 (base `0ae01e82fe66`, before the benchmark kit was added to the repository). Run the kit from a checkout containing this directory, but use a separate SDK environment and a pinned Claude Code executable:

```sh
uv venv ../catalog-sdk --python 3.12
uv pip install --python ../catalog-sdk/bin/python 'local-operator[all]==0.117.5'
npm install --prefix ../catalog-cli @anthropic-ai/claude-code@2.1.329
SDK="$(cd ../catalog-sdk && pwd)/bin/python"
CC="$(cd ../catalog-cli && pwd)/node_modules/.bin/claude"
python -m benchmarks.automation_pipeline.run --lop-python "$SDK" --claude-bin "$CC" \
  --dry-run --limit 1 --out ../catalog-version-check
python -c 'import json; m=json.load(open("../catalog-version-check/summary.json"))["run_identity"]; print(m["lop_version"], m["claude_version"]); assert (m["lop_version"], m["claude_version"]) == ("0.117.5", "2.1.329 (Claude Code)")'
```

Use the same `--lop-python "$SDK" --claude-bin "$CC"` on the live command. The version probe and SDK worker both import the SDK from that interpreter before adding the checkout for benchmark code. Match the published corpus and prefix hashes to reproduce the workload, not the historical pre-`--reverify` runner hash.

A plain `--dry-run` needs neither client installed: an absent SDK or Claude Code executable is recorded as a null version. Explicit `--lop-python` and `--claude-bin` selections still require a successful version probe, including during a dry run.

The following commands **spend money**. Set credentials outside the command line. For the Anthropic API, export `ANTHROPIC_API_KEY`; for Bedrock, use a working AWS credential chain with model invocation permissions. With an SSO profile, sign in before the run. Without an explicit AWS access key, each isolated Bedrock home links only the existing `.aws/sso` and `.aws/cli` cache directories, so normal SDK token refresh can update those shared caches. The rest of the AWS directory is not linked.

```sh
python -m benchmarks.automation_pipeline.run --provider anthropic --model claude-sonnet-4-6 \
  --effort medium --max-turns 12 --limit 1 --budget-usd 2 --out ../catalog-api-canary
python -m benchmarks.automation_pipeline.run --provider bedrock --region ca-central-1 \
  --aws-profile benchmark --model ca.anthropic.claude-sonnet-5-5 \
  --limit 1 --budget-usd 2 --out ../catalog-bedrock-canary
```

Inspect the canary's per-request receipts, citations, audit and costs. For a full run, change `--limit 1` to `--limit 36`, select a suitable budget and a fresh directory. The limit counts **measured pairs**, not the warmup. `--budget-usd` is a **pre-pair** stop: spend includes both warmups and it can overshoot by one pair. It is not a provider-side spending limit. An unpriceable receipt or timeout stops the batch rather than treating a failed request as free. Supply `--custom-rates 2.20,0.11,2.75,4.40,11.00` to override the table (USD per million fresh input, cache read, five-minute write, one-hour write and output tokens, respectively). Example prices are not a vendor quote. Recheck rates for the account, region and date.

## Workload and controls

All names and sources are fictional. `corpus.py` builds a dedicated warmup and 36 measured projects: 12 maintained infrastructure packages, 12 legacy packages (historical claims conflict with current notices), and 12 commercial or lightly documented packages. Six of the last group have sparse records. Archive notices, month-only dates, absent fields, separate registry manifests and twelve namesake extensions distinguish retrieval from guesswork. Search ranks the same pages by token overlap, rarity and weighted document frequency; the only other operation is fetching an exact page. Portal links resolve against the catalog root. No web service or clock feeds the corpus. Hashes identify the full answer key and page bundle.

Each client receives the same target-last prompt, exact model identifier, medium effort, turn cap and stdio server. The only catalog tools are `search` and `fetch`. Command-line and SDK tool namespaces differ, not their implementations. Each arm gets its own empty home shared across its batch, with a fresh conversation per record. The first record warms **both** arms and never enters paired statistics. Measured records rotate across selected strata. Zero-based even pairs run SDK first; odd pairs run CLI first. Wall time includes child startup. Prompt caches are provider-managed: a warmup is not proof of a cache hit. Inspect the first request's reported cache-read bucket. Underlying client system prompts, tool packaging, provider latency and cache state remain properties of the treatments; equal user prompts do not imply identical wire requests or repeatable live completions.

## Reading the evidence

* `records.jsonl`: one ordered pair per line, including warmup, with run identity, output text, per-call token buckets, component prices and the server's independent audit. A parser or transport failure leaves a partial row and prevents a new pair. The CLI aggregates assistant snapshots by message ID, reconciles terminal stream usage, then checks the model total. The SDK checks turn-end usage against its request receipts. No aggregate cache creation is charged twice.
* `summary.json`: paired and per-stratum results. Accuracy is the share of **all 14 slots** correct, including justified nulls. Grounded factual fill is correctly grounded non-null fields divided by available non-null facts. Hallucination rate is the fraction of genuinely absent slots filled (zero when there are none). These rates are averaged by project. Every citation for a field must name a page actually fetched successfully **and** listed as evidence for that field; a search hit alone is not evidence. Wrong day precision, ungrounded predictions, schema validity and completion are also reported. Missing keys never earn null credit. Boolean and integer values do not compare interchangeably.
* Cost is the **ratio of sums**, not the average of per-record ratios. The one-sided 95% Fieller upper endpoint solves `(mean_x - r mean_y)^2 = t(.95,n-1)^2 var(x-r y)/n` using the paired covariance. An unidentified/unbounded ratio is `null`. A seeded pairs bootstrap resamples whole records with replacement 10,000 times (seed 20261202). The 95th percentile bounds cost; the 5th percentile bounds SDK-minus-CLI quality. For hallucinations smaller is better, so the 95th percentile of that delta also matters. A single canary yields no interval. Intervals describe variability across these records; they are not simultaneous confidence guarantees or measurements of rerun variance.
* `REPORT.md` and `SHA256SUMS`: readable verdict and file integrity. A full-batch claim requires both cost bounds at or below 0.50, nonnegative lower bounds for accuracy and fill, a nonpositive upper bound for hallucinations, and all records completed with valid schema. Inspect precision and citation defects separately. Per-stratum estimates, cache hits, calls, elapsed times and wins/ties/losses expose variation hidden by a pooled total.

To repeat the paid reference protocol after a successful canary:

```sh
python -m benchmarks.automation_pipeline.run --provider bedrock --region ca-central-1 \
  --model ca.anthropic.claude-sonnet-5-5 --effort medium --max-turns 12 \
  --limit 36 --no-structured-output --budget-usd 5 --out ../catalog-bedrock-full
```

This is one warm-batch workload, not a general cost or speed ranking. Provider-managed caches and model outputs can differ on a fresh run.

Cache-write pricing fails closed if a positive aggregate lacks a TTL split. Only when independent evidence establishes five-minute writes for **both** clients, pass `--cache-write-ttl-fallback 5m`. This assumption is recorded in run metadata, with the unsplit token count per arm record; the original turn buckets remain unchanged. Partial or inconsistent splits are never repaired. Region alone does not establish TTL.

### What this workload measures

![First-turn cache reads averaged 99.6% of input for local-operator vs 24.8% for Claude Code; 5m cache writes were 74.0% lower.](figures/mechanism-cache.svg)

The shared handbook (`extraction-guide.md`), schema and worked examples precede one per-record target. The SDK can insert a render-time cache breakpoint at the static/dynamic delimiter. Both arms receive identical user text. Claude Code uses its standard single-prompt `--print` path; manually moving the handbook into `--append-system-prompt` would be a separate user-side optimization, not this treatment. Search indexes directory, upstream, registry and extension entries; release history is part of the upstream portal, and a governance page, when available, requires following a link. Portal navigation, badges and registry manifests are visible to both clients. The SDK's tool-result normalization can remove presentation markup while retaining the extracted facts and the next-hop links. Its harness overhead is another possible contributor; a paired total cannot attribute savings separately to caching, normalization or overhead. This synthetic workload is not a representative sample of the web. Longer static instructions and richer pages can change the ratio; compare live receipts rather than inferring token savings from a character reduction or a dry run.

Active projects have an upstream portal with release history, a linked governance page, and a registry manifest. Only the manifest publishes the active project’s license and supported platform targets. Archived projects have a portal and a governance transition notice, but no registry. Commercial and sparse projects have a short product page without a separate changelog or governance page; only six also publish a concise package manifest. Clients choose which sources to fetch: these are available page counts, not mandatory call counts.

For this corpus snapshot the mean Markdown page-body size reduction is 31.82%; registry bodies average 20.91% (including six short plain manifests). The mean across all 99 page bodies is 29.73%. Passing the actual serialized `fetch` response through `normalize_tool_text(..., tool_name="fetch", text_rendering=True)` yields 28.59% overall. Neither percentage measures billing. The tests check that every cited fact and every governance table destination survives both transformations.

### Native structured output and ablation

By default both clients expose exactly `search` and `fetch`, without native schema enforcement or a synthetic output tool. The shared prompt requests one compact JSONL record; both arms use the same scorer. With the opt-in `--structured-output`, the SDK receives the shared schema as `SessionSpec.output_schema`, with JSON output and two allowed validation retries. Claude Code receives the same schema through `--json-schema`; its native `StructuredOutput` tool delivers the final object. This is an output mechanism, not a third data source. The CLI adapter tracks those calls separately; cost accounting includes all reported turns and the independent audit counts only actual catalog calls. `--no-structured-output` explicitly selects the default for both clients without changing the extraction prompt or scorer. Use a fresh output directory for each ablation and compare like modes. The requested mode is recorded in `summary.json` under `run_identity.structured_output`. A dry run exercises wiring and deterministic scoring; it does not measure native model behavior or cost.
