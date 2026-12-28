# PR #6017 Wave-1 remediation TUI evidence

Product branch: `rc/p4-cloud-runner-bff` @ `675652ac8a1f42949e522c28e72ced7b2923af14`
Rendered via `OperatorApp.run_test(size=(120, 40))` + `scripts.visual_capture.save_capture` + `rsvg-convert` (PNG 960x680).

- `01-picker-cloud-rows.png`: picker with cloud + local rows; detail card `Radient Cloud · Running`, zero hex session IDs.
- `02-picker-cloud-search.png`: picker filtered on `cloud` (3 matches — only cloud rows, local excluded, zero hex IDs).
- `03-network-cloud-row.png`: `/network` panel unpaired state advertising `/network cloud`.
