# Automation pipeline benchmark

Full paired run meets the cost and primary quality bounds.

Measured pairs: 36. Stop: complete. Known spend including warmup: $2.572903.

## Run identity
```json
{
  "structured_output": false,
  "mode": "live",
  "provider": "bedrock",
  "model": "ca.anthropic.claude-sonnet-5-5",
  "region": "ca-central-1",
  "effort": "medium",
  "max_turns": 12,
  "timeout_s": 180,
  "limit": 36,
  "strata": [
    "active-oss",
    "legacy-archived",
    "commercial-or-sparse"
  ],
  "budget_usd": 5.0,
  "git_sha": "0ae01e82fe66a7a0e275101b6fca3bfd9338839c",
  "source_version": "0.117.5",
  "corpus_sha256": "59b299b6cc56e81f01ba4db46d341552b9f30447d3b7beb94b5b518c076cf00d",
  "prefix_sha256": "273f6d193a9868d8d0162154b13fe92a859296ba0677551013f118f7c513c8f4",
  "runner_sha256": "84afe49fb0d9f7fce785a0d9503201b00408bf8647e3ba34b01c24a5d4ac1afb",
  "rates": {
    "fresh_input": 2.2,
    "cache_read": 0.11,
    "cache_write_5m": 2.75,
    "cache_write_1h": 4.4,
    "output": 11.0
  },
  "cache_write_ttl_fallback": null,
  "lop_version": "0.117.5",
  "claude_version": "2.1.329 (Claude Code)"
}
```

## Paired measurements
```json
{
  "pairs": 36,
  "ratio": 0.4864120318122071,
  "fieller_upper": 0.49692808173638836,
  "bootstrap_upper": 0.4960488770222496,
  "bootstrap_lower": {
    "eligible_accuracy": 0.0,
    "grounded_factual_fill": 0.0,
    "hallucination_rate": 0.0
  },
  "hallucination_delta_upper": 0.0,
  "quality_delta": {
    "eligible_accuracy": 0.0,
    "grounded_factual_fill": 0.0,
    "hallucination_rate": 0.0
  },
  "seed": 20261202,
  "n_boot": 10000,
  "lop": {
    "usd": 0.80597209,
    "warm_hits": 36,
    "costs": {
      "fresh_input": 0.0006336,
      "cache_read": 0.11601524,
      "cache_write_5m": 0.30843725,
      "cache_write_1h": 0.0,
      "output": 0.380886
    },
    "turns": 108,
    "tool_calls": 121,
    "wall_s": {
      "mean": 9.337747100692972,
      "median": 9.325667875004001,
      "p90": 11.266230082983384
    },
    "quality": {
      "eligible_accuracy": 1.0,
      "grounded_factual_fill": 1.0,
      "hallucination_rate": 0.0
    },
    "counts": {
      "schema_valid": 36,
      "completed": 36,
      "ungrounded_drop_count": 0,
      "fabricated_precision_count": 0
    }
  },
  "cc": {
    "usd": 1.656974,
    "warm_hits": 36,
    "costs": {
      "fresh_input": 0.0005456,
      "cache_read": 0.12304765000000001,
      "cache_write_5m": 1.18657275,
      "cache_write_1h": 0.0,
      "output": 0.346808
    },
    "turns": 124,
    "tool_calls": 116,
    "wall_s": {
      "mean": 7.308995042807106,
      "median": 7.325370353995822,
      "p90": 8.566911667003296
    },
    "quality": {
      "eligible_accuracy": 1.0,
      "grounded_factual_fill": 1.0,
      "hallucination_rate": 0.0
    },
    "counts": {
      "schema_valid": 36,
      "completed": 36,
      "ungrounded_drop_count": 0,
      "fabricated_precision_count": 0
    }
  },
  "both_warm": 36,
  "wins_ties_losses": {
    "cost": [
      36,
      0,
      0
    ],
    "eligible_accuracy": [
      0,
      36,
      0
    ],
    "grounded_factual_fill": [
      0,
      36,
      0
    ],
    "hallucination_rate": [
      0,
      36,
      0
    ]
  }
}
```

See summary.json for stratum estimates.
