# Evidence for the `tool.steps` browser batching PR (not product code; never merge)

- `steps_ok_open.png`, `steps_fail_open.png`: real `OperatorApp` frames (120x30, `scripts.visual_capture.save_capture`,
  rasterised with `rsvg-convert`) of a turn that opens a page and then runs five browser steps in one `eval` call,
  with the turn fold opened. Produced by `shot.py`.
- `bench.py`: the fixed benchmark (open form, fill 3 fields, submit, read confirmation, open a second page, extract a
  value) as scripted tool calls through a real `Session`/loop and the real `browser` and `eval` tools. Variants:
  `main` (one call per step), `eval` (hand-written loop), `steps` (`tool.steps`).
- `checks.py`, `checks_steps.py`: the per-step gate checks (guardrail rule, approval per step, `secret_ref`, intent on
  the wire, the four host refusals).
- `peer.mjs`: the scratch loopback browser host. Ownership/open/goto/close run through the repo's own
  `extension/tests/fixtures/ownership.mjs` (real bundled `nav.ts` + `ownership.ts` over an in-memory `chrome.*`);
  the page actions (`read`, `type`, `click`, `snapshot`, `press`) are MODELLED over the three static pages in `pages/`,
  returning the result keys the extension's commands return. It is not a real Chromium.
- `run.sh`: runs any of the above under a fresh `HOME`/config with `CMUX_*`/`LOP_*` stripped and no `cmux` on PATH.
  `BAB_WORKTREE=<checkout> ./run.sh bench.py steps --json`
