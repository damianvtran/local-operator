# Benchmark catalog

Keep executable kits, their input snapshots and their licensing/provenance
records together. Generated files in a published, checksummed kit may be
reproduction references, not disposable local output.

## Self-contained kits

- [Automation pipeline benchmark](automation_pipeline/README.md): 36 paired catalog extractions, citation-verified quality, model-token pricing, and a zero-spend replay.

- [Harness-cost analysis](harness_cost/README.md): exploratory, single-run
  historical study of harness cost under a production-scale configuration,
  with corrections, an independent review and zero-spend regeneration. It leads
  with observed costs; its configuration differences are listed per harness,
  alongside its caveats. Its manifests, snapshots, licenses, checksums and
  validation outputs are part of the reproducible artifact.
- [OSWorld 2.1 results and replay](osworld_2_1/README.md): Gen 35
  (`local-operator 0.134.10`, commit `3ebe46ae7fe`) same-model matched
  evaluation (`408` frozen episodes vs. Claude Code `2.1.337` and Codex CLI
  `0.174.0`, official `claude-sonnet-4.6` judge), leading with head-to-head
  grouped bar charts and a combined Cost × Performance frontier matrix,
  complete replicability metadata, and credential-free byte-for-byte replay.
- [OSWorld adapter](osworld_v2_adapter/README.md): shared runnable package,
  with a checked-in 2.0 default manifest (`osworld-v2-2026.08.08`) and explicit
  2.1 release selection. See the
  [OSWorld apparatus documentation](../docs/benchmarks/osworld_2/README.md)
  for environment and methods.

## Runtime performance harnesses

The [performance and cost guide](../docs/BENCHMARKS.md) describes harness
measurements. Runnable `bench_*.py` entrypoints remain in [`scripts/`](../scripts/)
so their imports and established commands do not change just to tidy the tree.
Additional methodology and results live under
[`docs/benchmarks/`](../docs/benchmarks/), including
[session efficiency](../docs/benchmarks/session-efficiency/).

Some scripts call live providers or require external services. Read the script's
help and its associated protocol first; do not equate a successful offline check
with a live benchmark result. Put new run output in scratch storage (or the
ignored root `bench/` measurement store where a script expects it), then attach
PR-specific evidence to the PR rather than committing it.

For behavioral evaluations, cases and labels, see the
[evaluation catalog](../evals/README.md). The
[documentation map](../docs/README.md) indexes design and historical records.
