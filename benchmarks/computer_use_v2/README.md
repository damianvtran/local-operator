# Computer-use v2 benchmark (design §4.13)

End-to-end harness for Local Operator Computer: boots an isolated config root
and a fake `proto: 1` companion, then runs the scenarios from
`local_operator/computer_use/bench_scenarios.py` through the real `computer`
tool, reflex model call and desktop-voice ingress, and writes a JSON receipt
plus a Markdown summary.

## Run

```bash
PYTHONPATH=. python scripts/bench_computer_v2.py \
  --json-out benchmarks/computer_use_v2/bench-receipt-YYYY-MM-DD.json \
  --md-out   benchmarks/computer_use_v2/bench-receipt-YYYY-MM-DD.md
```

`--smoke` runs the CI-friendly subset (~seconds); the default runs every
scenario (real-host-only ones are reported `skipped` with the missing
capability named). `--baseline FILE --compare` diffs against a stored receipt
and exits non-zero on a regression.

## Scenarios (16)

`open_app_and_type`, `cross_app_sequence`, `locate_and_click`,
`screen_question_reflex`, `background_handoff`, `voice_turn_ingress`,
`lease_contention`, `human_interference`, `edge_sheet_window`,
`edge_covered_window`, `edge_hung_app`, `edge_missing_permission`,
`provider_failover`, `pointer_resolves_element`,
`pointer_trail_in_reflex_context`, `pointer_history_on_demand`.

## Receipt

`bench-receipt-2026-12-25.json` / `.md` — schema `computer_v2_bench/1`,
driver: fake companion, fake model, real-router/fake-pool voice.
Result: **16 passed, 0 failed, 0 skipped**, 40 steps.

Unit coverage lives in `tests/unit/computer_use/test_bench_v2.py`.
