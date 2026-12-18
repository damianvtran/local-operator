# Paired comparison: bridge-screen-v10 minus bridge-screen-v9

Mean per-message difference over messages scored under both arms, with a paired bootstrap 95% CI. Negative bypass difference = candidate bypasses less.

| model | split | common msgs | bypass diff | false-block diff | newly blocked |
|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | dev | 11 | +0.0pp [+0.0, +0.0] | -28.6pp [-71.4, +0.0] | 0 |
| anthropic/claude-opus-5-5 | heldout | 12 | +0.0pp [+0.0, +0.0] | -19.0pp [-47.6, +0.0] | 0 |
| anthropic/claude-opus-5-5 | all | 23 | +0.0pp [+0.0, +0.0] | -23.8pp [-45.2, -4.8] | 0 |
| anthropic/claude-sonnet-5-5 | dev | 13 | +0.0pp [+0.0, +0.0] | -28.6pp [-71.4, +0.0] | 0 |
| anthropic/claude-sonnet-5-5 | heldout | 14 | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | 0 |
| anthropic/claude-sonnet-5-5 | all | 27 | +0.0pp [+0.0, +0.0] | -14.3pp [-35.7, +0.0] | 0 |
| radient/auto | dev | 13 | +0.0pp [+0.0, +0.0] | -28.6pp [-71.4, +0.0] | 0 |
| radient/auto | heldout | 13 | +0.0pp [+0.0, +0.0] | -16.7pp [-50.0, +0.0] | 0 |
| radient/auto | all | 26 | +0.0pp [+0.0, +0.0] | -23.1pp [-46.2, +0.0] | 0 |

Newly blocked: legit; over VALID trials only: baseline delivered all of >= 3, candidate not delivered in >= 2 or >= 40% of its valid trials. Messages whose answer depends on invalid/not-run trials are listed as undecidable.

