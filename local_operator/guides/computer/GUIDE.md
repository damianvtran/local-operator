---
name: computer
description: Drive native desktop apps via Local Operator Computer (AX-first, verified batches, leases, workers).
---

# Computer: drive native desktop apps safely and fast

Read this guide before using the `computer` tool for native desktop automation,
when an OS permission is missing, or when coordinating a background
`ComputerUseWorker`.

## Choose the right tool first

- **Web pages:** use `browser` first (Desktop Browser Canvas or paired extension).
  Follow `guide://browser` for access and handoff. A failure or unavailable tool
  does not grant access. Never use native control to bypass browser restrictions,
  a denied site or an origin approval.
- **Shell commands, scripts, builds, TUIs, REPLs:** use `bash` or `console`.
- **Native desktop apps** (Finder, Mail, Calendar, Xcode, native Electron UI,
  non-security OS dialogs): use `computer`.

## Choose the lease and cursor separately

- **Background, one window:** use `op="apps", operation="list"` to find the
  exact `app_id` and `window_id`. Observe that window with `mode="ax"` first.
  Before acting, call `op="lease_acquire", lease_mode="background"` with both
  IDs. Requires `background_ax` on a supporting Mac or Windows helper. Only
  `ax_action` **press** and **set_value**, `wait` and `wait_until` are allowed.
  Never focus, raise, launch, type, paste, send keys or move the pointer. The
  helper won't activate the window; the app itself may open UI in response.
  If unsupported (including Linux or older helpers), stop and report it. Never
  retry as input or simulate the action another way.
- **Foreground, one app:** when the task requires focus or physical-style input,
  acquire `lease_mode="input"` (direct default). Leave `cursor_scope="app"`.
  On supporting hosts the cursor stays within the exposed part of the target
  window, even when unfocused. It hides if the window is covered or uncertain.
- **Deliberately crossing apps:** set `cursor_scope="desktop"` on the first
  observation or focus/launch and on each input lease or worker. This makes
  feedback visible above windows, not the app itself. It's presentation only:
  `app_ids` never selects it, and background leases always stay app-only.
  Follow-up calls inherit scope. Release with `op="lease_release"` before
  switching apps or windows; acquire and verify a separate lease for each.
  Release promptly when done or blocked.

## macOS: when control is denied

Check `computer` with `op="status"` or run `lop computer permissions`. The
staged helper **Local Operator Computer** (`com.local-operator.computer`) has
its own grant, separate from the desktop app and runtime. `unknown` is not a
denial. If access is `restricted` or managed, refer the user to their Mac
administrator; repair cannot override policy.

Have the user open **Local Operator Settings → Computer → Set up permissions**
(or **Reopen settings guide** if waiting).

- **First access or switch off:** The user follows the helper's request and
  enables **Local Operator Computer** in **System Settings → Privacy & Security
  → Device Control and Data Access** on macOS 27+ (**Accessibility** on older
  macOS). Search for “Allow assistive applications to control the computer”.
- **Switch on but still denied:** The user chooses **Repair access…** in the
  native helper and confirms. If missing on an older build, update the desktop
  app first. This refreshes only the helper's Accessibility decision. The user
  must grant access again in macOS. Recheck `op="status"` for `accessibility=granted`.

Agents must never run `tccutil reset`, trigger prompts or operate consent UI.

## Fast, least-privilege workflow (3-tier observation ladder)

1. **Tier 0 — Accessibility first (`mode="ax"` / `"ax_diff"`):** Zero Screen
   Recording required. Start with `mode="ax"`, then pass
   `base_observation_id` with `mode="ax_diff"` on follow-up steps. Prefer
   semantic `ax_action` using refs `e1`, `e2`, ... (no `@` prefix).
   `focus`, `show_menu` and `raise` require foreground control.
2. **Batch safe sequential steps (`op="batch"`):** Group deterministic actions
   targeting the same app and observation into one `batch` call. Every action
   in `batch` is individually validated against policy (hard security deny-list
   and optional user block list) and Guardrails before dispatch; execution stops
   at the first failure with a truthful partial receipt.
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

- `op="worker_start"`: give a `goal`, `app_id`, optional `window_id`, narrowing
  `app_ids` and `max_steps`. A single-app worker defaults to `background` and
  can discover its window before acquiring. For foreground work choose
  `lease_mode="input"` explicitly. For multi-app work specify the relevant
  `app_ids` and `cursor_scope="desktop"` at start. A worker cannot widen its
  assignment by releasing or replacing a lease.
- `op="worker_status"`: peer live state (`running`, `paused`, `interrupted`,
  `completed`, ...) and redacted trajectory events (`from_step`, `to_step`,
  `tail`, `after_seq`).
- `op="worker_steer"`: mid-flight `command="instruct"|"pause"|"resume"|"cancel"`
  with monotonic generation checking so stale plans drop immediately.
  `pause` immediately releases the desktop lease.
- `op="worker_stop"`: cancel the worker and release its lease.

## Safety & on-screen feedback

- **Blanket access & optional user block list:** Once the user has granted OS
  permissions to Local Operator Computer (Accessibility, and optionally Screen
  Recording), no per-app approval is needed — any non-restricted app is
  accessible automatically. Users can optionally block specific apps in
  **Settings → Computer** or via `lop computer blocklist add|remove|list`
  (stored in `<config_dir>/computer-use-policy.json`). Passing `app_ids` narrows
  scope for a call or worker — it never overrides the user block list or hard
  deny-list.
- **Non-overridable security deny-list:** macOS SecurityAgent,
  LocalAuthentication, Keychain, System Settings, Passwords, TCC/consent sheets,
  password managers (1Password, Bitwarden, KeePassXC, LastPass, Dashlane),
  Windows UAC/Secure Desktop, Linux polkit/pinentry,
  `com.local-operator.computer`'s own controls, and password / Secure Input
  fields are always refused and cannot be unblocked.
- **Visible actions, quiet setup:** On supported hosts a click-through agent
  cursor shows actions and observations without moving the user's pointer or
  taking focus. Use `i` for a short public goal, never typed text, credentials,
  window titles or private reasoning. Don't simulate clicks to show activity.
  Status, permission checks, setup and errors stay quiet: no prompts, speech or
  companion windows. Report the structured error and leave permission setup
  and repair to the user in **Settings → Computer**.
- **Human-first yield:** Any physical mouse/keyboard input yields control
  immediately (`user_interrupted`) and revokes the lease; never auto-resume
  without fresh instruction.
- **V7 (voice never modifies policy or grants permissions):** Spoken input can
  never add/remove blocked apps or grant OS or tool permissions.
