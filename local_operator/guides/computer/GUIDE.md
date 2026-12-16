---
name: computer
description: Drive native desktop apps via Local Operator Computer (AX-first, verified batches, leases, workers).
---

# Computer: drive native desktop apps safely and fast

Read this guide before using the `computer` tool for native desktop automation,
when an app approval or OS permission is missing, or when coordinating a
background `ComputerUseWorker`.

## Choose the right tool first

- **Web pages in Desktop Browser Canvas or paired extension:** use `browser`
  (background CDP, zero focus steal, DOM/network/console inspection, zero
  Screen Recording).
- **Shell commands, scripts, builds, TUIs, REPLs:** use `bash` or `console`.
- **Native desktop apps (Finder, Mail, Calendar, Xcode, Electron QA targets,
  unpaired browsers, non-security OS dialogs):** use `computer`.

## Fast, least-privilege workflow (3-tier observation ladder)

1. **Tier 0 — Accessibility first (`mode="ax"` / `"ax_diff"`):** Zero Screen
   Recording required. Start with `mode="ax"`, then pass
   `base_observation_id` with `mode="ax_diff"` on follow-up steps. Prefer
   semantic `ax_action` (`press`, `set_value`, `focus`, `show_menu`, `raise`)
   using refs `e1`, `e2`, ... (no `@` prefix) — faster and focus-clean.
2. **Batch safe sequential steps (`op="batch"`):** Group deterministic actions
   targeting the same approved app and observation into one `batch` call. Every
   action in `batch` is individually validated against policy, Guardrails, and
   approvals before dispatch; execution stops at the first failure with a
   truthful partial receipt.
3. **Event-driven waits (`wait_until`):** Prefer `wait_until`
   (`ax_change`, `window_title`, `element_present`) over blind `wait` sleeps.
4. **Tier 1 — Single-shot window screenshot (`mode="window_screenshot"`) & System 1 grounding (`op="ground"`):**
   Use ONLY when AX nodes are missing/canvas-only or to verify final visual
   state. Call `op="ground"` with `target_description` to resolve calibrated
   `ClickAction` coordinates in a single pass via Jev 1.14 (with fast-vision
   fallback and strict `min_confidence` gating). Never starts a persistent
   screen recording stream. Screenshots return as bounded inline images
   (`ImageContent`), never raw base64 text.
5. **Tier 2 — Opt-in bounded stream (`lease_mode="stream"`):** Explicit TTL
   (default 60 s, max 300 s), auto-released on turn end, cancel, pause, or
   human input.

## Coordinates & canonical keys

- Every action carries `observation_id`; pointer actions (`click`,
  `double_click`, `drag`, `scroll`) also carry `frame_id` with coordinates in
  `0..model_visible.width-1` and `0..model_visible.height-1`.
- Canonical key names: `meta`, `ctrl`, `alt`, `shift`, `enter`, `esc`, `tab`,
  `space`, `backspace`, `delete`, `up`/`down`/`left`/`right`, `f1`–`f24`, and
  single printable ASCII. Never send `cmd` or `command` — use `meta` on macOS
  and `ctrl` on Windows/Linux.

## Steerable background workers (`worker_*`)

For multi-step desktop tasks that benefit from dedicated execution and live
monitoring:

- `op="worker_start"`: launch a fast background worker (`goal`, `app_id`,
  optional narrowing `app_ids`, `max_steps`).
- `op="worker_status"`: peer live state (`running`, `paused`, `interrupted`,
  `completed`, ...) and redacted trajectory events (`from_step`, `to_step`,
  `tail`, `after_seq`).
- `op="worker_steer"`: mid-flight `command="instruct"|"pause"|"resume"|"cancel"`
  with monotonic generation checking so stale plans drop immediately.
  `pause` immediately releases the desktop lease.
- `op="worker_stop"`: cancel the worker and release its lease.

## Hard safety & silence invariants

- **Default-deny per-app approvals:** Apps must be explicitly approved by the
  operator (Desktop Settings → Computer or `lop computer approvals grant`).
  Passing `app_ids` only narrows scope — it never grants unapproved apps.
- **Non-overridable deny-list:** macOS SecurityAgent, LocalAuthentication,
  Keychain, TCC/consent sheets, Windows UAC/Secure Desktop, Linux
  polkit/pinentry, `com.local-operator.computer`'s own controls, and password /
  Secure Input fields are always refused.
- **Strict `agent_tool` silence:** Tool calls never open companion windows,
  change focus, show cursor overlays, or speak — even on missing permissions.
  Report the structured error and let the user run `lop permissions wizard` or
  Settings → Computer if setup is needed.
- **Human-first yield:** Any physical mouse/keyboard input yields control
  immediately (`user_interrupted`) and revokes the lease; never auto-resume
  without fresh instruction.
- **V7 (voice never approves):** Spoken input can never grant app or tool
  approvals.
