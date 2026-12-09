# Local Operator v0.118.36 — #4939 cold-wake evidence

This is a dedicated evidence branch, not product code. The runtime was the non-editable installed release generation `20261209T092357Z-0.118.36` on Linux, corresponding to tag commit `71a6b22720669e45a27a0bccef4193b9157b9aa6`. The real wake supervisor launched the real released runtime with one synthetic scheduled wake per cold session; the only model backend was the package's built-in `test/mock`. No network provider, credentials, pytest, host session, live config, or live anchors participated. The fixture used a private mount/PID/network namespace with loopback only, isolated HOME/config and an explicit environment allowlist. No shared service was installed or repointed.

- [`proof-rows.json`](proof-rows.json): selected exact raw journal values, row IDs, synthetic target IDs, and observer/teardown lines for the intact, held-fork definition mismatch, and held-fork manager pin mismatch. The `<attachment-notice>` is *model-facing* in `system_prefix` and `session_state`; the separate warning text is rendered on TUI reopen, not a user/assistant notice row.
- [`changed.png`](changed.png) and [`changed.geometry.json`](changed.geometry.json): the real installed TUI over the **same** changed-case post-wake journal. **Textual compositor fallback, not a terminal/PTY capture.** Grid 84×26, 672×442 native pixels, two warning rows at zero-based region `[2,7,80,2]`, 74 body cells. The capture helper alone came from `scripts/visual_capture.py` at the release tag. The geometry's HOME prefix is rendered as `~` when present.
- `4939-F-run.sh`, `4939-F-namespace.sh`, `4939-F-check.py`, `4939-F-render.py`: the one-off run, namespace, native fixture/wake assertion and no-provider rendering recipes (home path and UID expressed as variables; no case outcomes hard-coded). The default `check` mode runs the installed CLI and wakes cold sessions. `render-only` reopens those sessions in-process and cannot make a model request. `render` runs both phases serially.

On the matching node with the released build active, `rsvg-convert`, a local core clone at `~/local-operator` containing the release tag, and permission for unprivileged namespaces:

```bash
export LOCAL_OPERATOR_SCRATCHPAD="$PWD"  # this evidence checkout or a disposable copy
lop --version  # v0.118.36
root=$(mktemp -d "/run/user/$(id -u)/f4939.XXXXXX")
/usr/bin/time -f 'wall=%es harness_peak_rss=%MKiB' \
  /bin/bash ./4939-F-run.sh "$root" "$PWD/cold-wakes.log" check
/usr/bin/time -f 'wall=%es harness_peak_rss=%MKiB' \
  /bin/bash ./4939-F-run.sh "$root" "$PWD/capture.log" render-only
```

Inspect the exact temporary path reported by `mktemp`, then remove that private fixture only. All fixture processes on node2 were reaped before deleting its disposable roots. Do not run any attachment command on a live conversation to reproduce this check.
