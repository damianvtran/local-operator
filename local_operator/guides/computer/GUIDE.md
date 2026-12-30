---
name: computer
description: Summon, enable, configure shortcuts for, and drive native desktop apps via Local Operator Computer (hotkeys, inline setup card, AX-first automation, leases, workers).
---

# Computer: summon, enable, and drive native desktop apps safely and fast

Read this guide when the user asks how to pop up, toggle, enable, or change the
shortcut for Local Operator Computer, before using the `computer` tool for
native desktop automation, when an OS permission is missing, or when
coordinating a background `ComputerUseWorker`.

## Quick lookup: summoning, toggling & enabling Local Operator Computer

- **Default global summon/toggle shortcut:** **`⌥Space`** (`Option + Space`,
  stored as `alt+space`) on macOS; **`Ctrl+Space`** (`ctrl+space`) on Windows
  and Linux.
- **Opt-in by default:** Fresh installs start with the global shortcut disabled
  so Local Operator never steals `⌥Space` / `Ctrl+Space` without asking. The
  desktop app saves shortcut state in
  `<config_dir>/run/computer-use/computer-shortcut.json` (`enabled`, `value`)
  and syncs it to the companion.
- **How to dismiss / toggle off:** Press the **same summon shortcut** again
  while the floating pill is open to dismiss it immediately (stopping active
  voice capture cleanly). Pressing **`Esc`** stops active voice/speech/task
  first and dismisses the pill at rest.
- **Emergency stop (during desktop control):** **`⌘.`** on macOS (`Ctrl+.`
  where supported) immediately stops active control and releases leases.
- **Open without a shortcut (Desktop app):** Menu bar **View → Local Operator
  Computer → Open**.
- **Settings paths (Desktop app):** **Settings → Keyboard shortcuts → Local Operator Computer**
  (enable/disable and record hotkey) and **Settings → Computer** (OS
  permissions and optional blocked apps).
- **Don't confuse with Mini View (Quick Send):** Mini View uses its own
  separate shortcut (`⌘⌥⇧Space`, `keymap.quick_send`).
- **Best way to help the user enable or rebind it (inline UI):** When inline UI
  is available on the turn, prefer emitting a standalone `lop-ui`
  `computer_setup` card (see `guide://inline-ui`) alongside a brief prose
  summary instead of making the user navigate to Settings. The card lets the
  user enable Local Operator Computer, record or customize their summon hotkey,
  open it, or dismiss the card right in chat:

  ```lop-ui
  {"type":"computer_setup","title":"Enable Local Operator Computer","description":"Turn on the global shortcut to summon or dismiss the floating command bar from anywhere.","suggestedShortcut":"alt+space","ctaLabel":"Enable"}
  ```

  (Use `"ctrl+space"` on Windows/Linux, or omit `suggestedShortcut` to use the
  platform default automatically.)

## Choose the right tool first

- **Web pages:** use `browser` first (Desktop Browser Canvas or paired extension).
  Follow `guide://browser` for access and handoff. A failure or unavailable tool
  does not grant access. Never use native control to bypass browser restrictions,
  a denied site or an origin approval.
- **Shell commands, scripts, builds, TUIs, REPLs:** use `bash` or `console`.
- **Native desktop apps** (Finder, Mail, Calendar, System Settings ordinary
  panes, CapCut, Preview, Numbers, Notes, Xcode, native Electron UI,
  non-security OS dialogs): use `computer`. The `computer` tool is always
  available on desktop platforms: its first real call (`observe`, `apps`,
  `act`, `batch`, `lease_acquire`, ...) auto-starts the staged Local Operator
  Computer companion. If no companion binary is staged, the call returns a
  structured setup error (`details.setup` with the staged path, start command
  and install hint) instead of the tool disappearing. `op="status"` is strictly
  read-only and never launches the companion.

## Choose the lease and cursor separately

- **Background, one window:** use `op="apps", operation="list"` to find the
  exact `app_id` and `window_id` (the listing shows `pid`, `window_id`,
  `[focused]`, `[main]`, `[off-space]`, `[minimized]`, `(x,y WxH)` bounds, and
  `"title"`). Observe that window with `mode="ax"` first.
  Before acting, call `op="lease_acquire", lease_mode="background"` with both
  IDs. Requires `background_ax` on a supporting Mac or Windows helper. Only
  `ax_action` **press** and **set_value**, `wait` and `wait_until` are allowed.
  Never focus, raise, launch, type, paste, send keys or move the pointer. The
  helper won't activate the window; the app itself may open UI in response.
  If unsupported (including Linux or older helpers), stop and report it. Never
  retry as input or simulate the action another way.
- **Foreground (default `cursor_scope="desktop"`):** direct sessions
  auto-acquire an `input` lease when you call `apps(focus|launch)`, `act`, or
  `batch` on an allowed target, or you can call
  `op="lease_acquire", lease_mode="input"` explicitly. `cursor_scope` defaults
  to `"desktop"`: calling `apps(focus|launch|move|resize|minimize|zoom|close)`,
  `act`, or `batch` on another allowed app or window automatically releases the
  previous lease and acquires a new `input` lease for the new target (never
  bypasses hard deny-list, user block list, `app_ids` narrowing,
  `user_interrupted`, `background`, `stream`, or worker scope). So a multi-app
  sequence needs no `cursor_scope` setting at all. Pass `cursor_scope="app"`
  to pin input to one app; on supporting hosts the cursor then stays within
  the exposed part of the target window, even when unfocused, and hides if the
  window is covered or uncertain. Reusing an old `observation_id` for a
  different app returns a clear `stale_observation` error (not a spoofing
  denial): observe the new app or act without `observation_id`. Release
  promptly when done or blocked.
- **Creative & visual apps (CapCut, Preview, Figma, timelines, canvases):**
  use `lease_mode="input"` (with `cursor_scope="desktop"` when crossing apps,
  sheets, or display screenshots). Pass `return_screenshot=True` on `act` /
  `batch` to get the fresh post-action screenshot inline in 1 turn per step
  without a separate `observe` round-trip. Use `hover` to reveal tooltips or
  trim handles, `triple_click` to select lines or clips, `drag` (arbitrary
  `duration_ms >= 0` for long timeline drags) or `mouse_down`/`mouse_up` for
  precision drags/scrubbing, `button="right"` for context menus, and `apps`
  window ops (`move`, `resize`, `minimize`, `zoom`, `close`) to arrange windows.
- **Opening any macOS app (`cursor_scope="desktop"`):** Try `apps(launch|focus)`
  first; if direct launch fails or does not bring the app into focus, seamlessly
  open it via the **Dock** (`observe(app_id="com.apple.dock", mode="ax")` or
  full-display `observe(mode="screenshot")` and click the app icon), **Spotlight**
  (`key(keys=["meta", "space"])`, `type` the app name, `key(keys=["enter"])`), or
  **Finder**. Never refuse an ordinary app launch just because direct launch missed.
- **Two coexisting modes:** use top-level exclusive foreground control
  (`lease_mode="input"`, `cursor_scope="desktop"` (default) or `"app"`) for hands-off
  interactive work, and explicit `lease_mode="background"` (`cursor_scope="app"`)
  for parallel window-scoped AX workers across distinct apps without stealing
  focus.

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
   Recording required. Prefer compact `ax_diff` (~100 tokens vs ~1,500 tokens
   for an image) on structured native apps: start with `mode="ax"`, then pass
   `base_observation_id` with `mode="ax_diff"` on follow-up steps. Prefer
   semantic `ax_action` using refs `e1`, `e2`, ... (no `@` prefix).
   `focus`, `show_menu` and `raise` require foreground control.
2. **Multi-step goals (`op="command"`) — the default for more than one action:**
   When the goal takes more than one action in the same app (open → search →
   pick → confirm), send the WHOLE goal in one
   `computer(op="command", command="<goal>", app_id=..., max_steps=...)` call.
   The fast vision tier screenshots the target window each step, plans the next
   1-6 actions (normalized 0..1 coordinates) and runs them through the same
   policy/lease batch pipeline — no prior `observe` needed, and several steps
   land per model round trip. Read the returned receipt (`stop_reason`,
   `steps`); `stop_reason="max_steps"` or `"time_budget"` means send a
   follow-up `command` for what is left. One-step asks stay `apps`/`act`.
   Each round also carries a compact AX element directory of the target window
   (`ref`, role, label, bounds), so the planner can aim a click at a small
   labelled activation control by `ref` (the runtime clicks the element's exact
   centre) instead of guessing pixels. A coordinate click is kept exactly
   where the planner put it (the receipt still names the AX element it landed
   on); only a point that lands just *outside* an activating AX element
   (press/open/confirm/pick) within a few screen points snaps to that
   element's centre. A point contained in an element — a text field (even one
   exposing AXPress/AXConfirm), a slider, a text area — is never relocated.
   Coordinate fractions are carried at full float precision as normalized
   `(u, v)` targets (see below), so a click aims at an exact pixel — useful for
   a very specific point on a video-editor timeline, a slider or a canvas.
   When the target is too small to aim reliably, the planner can emit one
   planner-only control action `{"kind":"zoom","x":…,"y":…,"width":…,"height":…}`
   (fractions of the current screenshot, emitted alone in its step): the next
   screenshot is that crop of the window (never upscaled; kept until a new zoom
   or `{"kind":"zoom","reset":true}`), and the next plan's fractions are
   relative to the cropped frame — clicks in the zoomed frame land on the same
   desktop point (the step row records `outcome:"zoom"` and the crop, plus
   `changed:true` as a synthetic marker so the zoom never resets the blind-click
   digest; `done:true` with a zoom stops as done after applying it; bounded to
   2 zooms/step and 4 per command). Zoom needs the frame's logical capture
   bounds (`capture_bounds`/`crop_rect` from companion v0.84.6+); on a companion
   reporting only pixel geometry the zoom is refused as `invalid_action`.
   Modifiers work on pointer actions (`"modifiers"`: `shift`/`ctrl`/`meta`/`alt`);
   scroll with `ctrl`/`meta` zooms the view, and key chords `meta+=` / `meta+-`
   zoom in/out in zoomable apps.
   Each step row records its click receipt (`clicks`: planned/final
   frame point, screen point, button/modifiers, AX element) and `changed`,
   which is pixel-exact screenshot identity: an animating UI (caret, clock,
   spinner, composited pointer) reports `changed: true` every step and the
   no-op handling below simply never triggers. A click that changed nothing is
   never repeated blind: the loop first retries the same element as an AX
   press when it supports one; if the planner re-issues an identical click
   (same kind, point, button and modifiers) on an unchanged screen, that click
   is dropped — fresh non-click actions in the same plan still run — and when
   nothing else remains the loop stops with `stop_reason="no_change"` instead
   of burning `max_steps`. After a `no_change` stop, re-observe and act
   explicitly (`act` with an `ax_action` press or grounded coordinates) rather
   than resending the same command.
3. **Batch safe sequential steps (`op="batch"`):** Combine deterministic step
   sequences targeting the same app and observation into one `batch` call to
   save turns and tokens. Every action in `batch` is individually validated
   against policy (hard security deny-list and optional user block list) and
   Guardrails before dispatch; execution stops at the first failure with a
   truthful partial receipt.
4. **1-turn-per-step visual loop (`return_screenshot=True`):** On visual or
   sparse-AX apps (such as CapCut, timelines, canvases, or custom Electron UI),
   pass `return_screenshot=True` on `op="act"` or `op="batch"` to receive the
   fresh post-action screenshot inline without a separate `observe` round-trip.
   Unchanged frames are deduplicated automatically (`screenshot_unchanged=True`
   with the reusable `frame_id`) to avoid paying redundant vision tokens.
5. **Event-driven waits (`wait_until`):** Prefer `wait_until`
   (`ax_change`, `window_title`, `element_present`) over blind `wait` sleeps.
6. **Tier 1 — On-device Vision OCR (`mode="ocr"` / `include_ocr=True`), single-shot window screenshot (`mode="window_screenshot"`), & visual grounding (`op="ground"`):**
   - Use `mode="ocr"` when you need visible text and clickable bounding boxes
     with zero base64 screenshot payload (returns `frame_id` + `ocr_blocks` ready
     for `ClickAction`), or pass `include_ocr=True` with `mode="window_screenshot"`
     or `mode="screenshot"` to get both pixels and OCR boxes in one capture.
   - Call `op="ground"` with `target_description` to locate a target: on hosts
     advertising `vision_ocr`, `op="ground"` runs deterministic on-device Apple
     Vision OCR matching FIRST (`$0.00`, `<400 ms`) and seamlessly falls back to
     System 1 Jev / fast-vision on the already-captured frame for unlabeled icons
     or visual targets, returning a ready-to-run `click_action` dict in both
     `details["click_action"]` and the text summary.
   - Never starts a persistent screen recording stream. Screenshots return as
     bounded inline images (`ImageContent`), never raw base64 text. Secure Input
     fails closed for both screenshots and OCR text.
7. **Tier 2 — Opt-in bounded stream (`lease_mode="stream"`):** Explicit TTL
   (default 60 s, max 300 s), auto-released on turn end, cancel, pause, or
   human input.

## Action schemas, coordinates, keys & error recovery

Compact 1-line action schemas for `op="act"` (`action={...}`) and `op="batch"` (`actions=[...]`):

- `ax_action`: `{"kind":"ax_action","observation_id":"...","ref":"e1","ax_op":"press"|"set_value"|"focus"|"show_menu"|"raise","value":"..."}`
- `click`: `{"kind":"click","x":400,"y":150,"button":"left"|"right"|"middle"}` (observed form: add `observation_id`/`frame_id` for frame-relative pixels)
- `double_click`: `{"kind":"double_click","x":400,"y":150}`
- `triple_click`: `{"kind":"triple_click","x":400,"y":150,"button":"left"}`
- `hover`: `{"kind":"hover","x":400,"y":150}` (defaults to `settle="none"` when omitted)
- `mouse_down` / `mouse_up`: `{"kind":"mouse_down"|"mouse_up","x":400,"y":150,"button":"left"}` (defaults to `settle="none"` when omitted)
- `type`: `{"kind":"type","text":"Hello"}`
- `key`: `{"kind":"key","keys":["meta","k"]}` (shorthands `"key":"enter"` / `"keys":"meta+k"`, `"return"`→`"enter"`, `"escape"`→`"esc"` are normalized; never send `cmd`/`command`)
- `scroll`: `{"kind":"scroll","x":400,"y":250,"delta_x":0,"delta_y":-3}` (with `"modifiers":["ctrl"]` or `["meta"]` to zoom)
- `drag`: `{"kind":"drag","start_x":100,"start_y":100,"end_x":300,"end_y":220,"duration_ms":500}` (any `duration_ms >= 0`, optional `waypoints`)
- **Pixel-precise normalized targets (`normalized_points` capability):** every
  pointer action may carry optional unit fractions of its captured span
  alongside the untouched integer coordinates — `"u"`/`"v"` on `click`,
  `double_click`, `triple_click`, `hover`, `mouse_down`, `mouse_up`, `scroll`;
  `"start_u"/"start_v"/"end_u"/"end_v"` plus per-waypoint `{"u":…,"v":…}` on
  `drag`. Both fractions are required together, finite in `[0, 1]`. The
  companion maps `capture_bounds.origin + (u*width, v*height)` in double
  precision (clamped to `[0.5/native, 1-0.5/native]`, so `u=0`/`u=1` hit the
  first/last device-pixel centre) — no model-pixel quantisation, and a
  1-device-pixel drag is expressible at any display scale. Fractions are not
  remapped when the shown frame is resampled. On a companion without the
  capability the `u`/`v` keys are omitted on the wire and the legacy integer
  coordinates are dispatched instead. The `command` planner emits these
  automatically from its fractions, and the exported `suggested_drag_action` /
  `suggested_marquee_drag_action` helpers include them too; `op="ground"`'s
  `click_action` still carries integer frame pixels only.
  Optional `op="observe"` parameters: `crop: {x,y,width,height}` (window-relative
  logical points; the returned frame `<screenshot …>` caption includes
  `capture_bounds=…`) and `scale` (0 < scale <= 1, honoured unless `max_edge` is
  also given; frames are never upscaled past the model edge cap). `op="command"`
  honours an explicit `scale` the same way (omitting the default `max_edge`) and
  still bounds the planner screenshot client-side to the model edge cap.
- `wait`: `{"kind":"wait","duration_ms":250}`
- `wait_until`: `{"kind":"wait_until","observation_id":"...","until":"ax_change"|"window_title"|"element_present"|"visual_change"|"motion_stop","match":"...","timeout_ms":5000}`
- **Inline post-action screenshot (`return_screenshot=True`):** pass on `op="act"` or `op="batch"` to receive the updated screenshot + `observation_id` / `frame_id` inline in one turn without a separate `observe` call.
- **Window management (`op="apps"`):** `operation="list"|"focus"|"launch"|"move"|"resize"|"minimize"|"zoom"|"close"` (`move` requires `x`, `y`; `resize` requires positive `width`, `height`).

- **No prior observation needed:** `type`, `key`, `click`, `double_click`,
  `triple_click`, `hover`, `mouse_down`, `mouse_up`, `drag`, and `scroll` work
  without an `observation_id` or `frame_id`. Take pointer actions
  (`click`, `double_click`, `triple_click`, `hover`, `mouse_down`, `mouse_up`,
  `drag`, `scroll`) without `frame_id`/`observation_id`: x/y (or start/end) are
  top-left screen coordinates in display points (non-negative integers; finite
  floats are rounded). Pass `app_id` (or rely on the active lease/frontmost app)
  so the target app is still policy-checked. Frame-less actions require the
  companion to advertise the `direct_actions` capability; on an older companion
  the call is refused locally with `capability_unsupported` (details:
  `capability`, `actions`, `next_step`) and nothing is sent. Recover by calling
  `computer(op="observe", app_id=...)` and passing the returned
  `observation_id` (plus `frame_id` for pointer actions), or by updating Local
  Operator Computer.
- **Observed coordinates (optional):** when `frame_id` IS supplied (or
  `observation_id` resolves unambiguously to one cached frame), pointer
  coordinates stay frame-relative in `0..model_visible.width-1` /
  `0..model_visible.height-1`. `type`/`key`/`wait`/`wait_until` without
  `observation_id` are also auto-filled from the latest cached observation for
  the target app when one exists. `ax_action` still requires `observation_id`
  + `ref`.
- **One policy check per call:** observe evaluates policy once on the host's
  live response (`target`, `window_title`, `secure_input`); act/batch evaluate
  once using the cached observation's title and Secure Input when an
  observation is bound (app-level only when none is).
- **Canonical key names:** `meta`, `ctrl`, `alt`, `shift`, `enter`, `esc`, `tab`,
  `space`, `backspace`, `delete`, `up`/`down`/`left`/`right`, `f1`–`f24`, and
  single printable ASCII. Never send `cmd` or `command` — use `meta` on macOS
  and `ctrl` on Windows/Linux.
- **Recovering from `window_off_space` and `stale_observation`:**
  - `window_off_space`: the target window is on another macOS Space or off-screen
    (shown as `[off-space]` in `apps(list)`). Call
    `computer(op="apps", operation="focus", app_id=...)` to bring it into view,
    or use `record_start(scope="display")` for display-wide capture.
  - `stale_observation`: inspect the structured diagnostics (`reason`,
    `target_pid`, `frontmost_pid`, `occluder_owner`, `occluder_window_id`).
    Focus the target app if unfocused or occluded, then call `op="observe"` to
    obtain a fresh `observation_id` / `frame_id`.

## Screen recording (`record_start`, `record_stop`, `record_status`)

Record an H.264 MP4 video of a desktop window or full display on hosts
advertising the `screen_recording_video` capability (currently macOS). Recording
runs independently of `input`/`stream`/`background` leases, so you can record a
clean product demo while driving an app with `act`/`batch` watch-and-act
automation.

- **Start (`op="record_start"`):**
  - **Window vs display scope:** `scope` defaults to `"window"` when `app_id` or
    `window_id` is supplied, and `"display"` otherwise. Window scope enforces
    the hard security deny-list and user block list before starting; display
    scope excludes hard-denied apps, user-blocked apps, and
    `com.local-operator.computer`'s own host windows at the OS capture filter.
  - **Output path:** Omit `path` to write a private timestamped `.mp4` under
    `<config_dir>/computer-recordings/` (`0700`), or pass an explicit `.mp4`
    path (relative to `cwd` or inside this session's own scratchpad). Existing
    files, symlinks, `..` traversals, credential paths, and foreign config-dir
    paths are refused.
  - **Bounds & defaults:** `fps` (5–60, default 30), `max_width` (even integer
    480–3840, default 1920), `show_cursor` (default `true`), `timeout_s`
    (1–600, default 300), `max_bytes` (1–256 MiB, default 192 MiB). Zero capture
    resources are allocated until `record_start`.
- **Inspect (`op="record_status"`):** Read-only check returning active capture
  stats (`elapsed_s`, `frame_count`, `bytes`) or the most recent completed
  recording receipt (`last_stopped`, whether explicitly stopped or auto-stopped
  on `timeout_s`, `max_bytes`, `secure_input_stopped`, or `stream_error`).
- **Stop (`op="record_stop"`):** Finalizes the MP4 (`+faststart` `moov` atom)
  and returns duration, frame count, measured FPS, file size, `capture_bounds`,
  `backing_scale`, and `dropped_secure_frames`. Also collects an unconsumed
  auto-stop receipt cleanly.
- **Secure Input fail-closed:** Whenever macOS Secure Input is active (password
  fields, authentication prompts), frames are never appended to the video
  (`dropped_secure_frames` increments and a `secure_input_skipped` marker is
  written with no sensitive data).
- **`.events.jsonl` cursor/action sidecar (`record_events=true`):** Writes
  `<stem>.events.jsonl` next to `<stem>.mp4` with timestamped metadata
  (`t_ms`, `kind`, `app_id`, `window_id`, `x`, `y`, `capture_bounds`, `button`,
  `text_len`, `key` — never raw typed text or secrets). Use this timeline with
  `capture_bounds` and `backing_scale` in post-production to drive smooth zoom,
  pan, and callout cuts for product demos.
- **Cold-start multi-app continuous screen recording recipe:**
  1. `computer(op="record_start", scope="display", record_events=True)` (optionally
     pass `path="demo.mp4"`, `fps=30`, `show_cursor=True`).
  2. Drive App A: `computer(op="apps", operation="focus", app_id="com.example.AppA", cursor_scope="desktop")`
     → `observe(app_id="com.example.AppA", mode="ax")` (or `mode="ocr"` / `op="ground"`)
     → `act` / `batch`.
  3. Switch seamlessly to App B: `computer(op="apps", operation="focus", app_id="com.example.AppB", cursor_scope="desktop")`
     (automatically releases App A's lease and acquires App B's `input` lease
     while keeping `cursor_scope="desktop"` and continuous display recording)
     → `observe` → `act` / `batch`.
  4. Finish cleanly: `computer(op="lease_release")` and `computer(op="record_stop")`
     to finalize the `+faststart` MP4 and `.events.jsonl` sidecar.

## Steerable background workers (`worker_*`) & Executive Escalation

For quick 1–2 step on-screen actions (clicking a dialog button, switching a
Slack channel, opening an app via Dock/Spotlight), acting directly or delegating
to a fast `ComputerUseWorker` and waiting with `worker_status(wait_s=15)` avoids
slow polling loops. For multi-step desktop tasks, delegate on-screen UI loops to
a fast `ComputerUseWorker` (automatically launched on the fast `mid` tier for any
session, with pre-acquired `input` lease + immediate cursor + pre-seeded window
IDs/observation and rolling observation compaction) rather than driving slow
step-by-step UI turns from the executive session:

- `op="worker_start"`: give a `goal`, `app_id`, optional `window_id`, narrowing
  `app_ids`, `max_steps`, and optional `executive_session_id` (defaults to the
  calling session). Workers default to `lease_mode="input"` (`cursor_scope="desktop"`
  when multi-app or desktop-wide, or `"app"` for single-app unless `"desktop"` is
  requested) so interactive and creative apps immediately have pointer, keyboard,
  drag, and scroll control. Pass `lease_mode="background"` explicitly for parallel
  non-activating single-window AX control. A worker cannot widen its assignment by
  releasing or replacing a lease.
- `op="worker_status"`: peer live state (`running`, `paused`,
  `waiting_executive`, `interrupted`, `completed`, ...) and redacted trajectory
  events (`from_step`, `to_step`, `tail`, `after_seq`), plus any pending
  escalation question. Pass `wait_s` (e.g. `wait_s=15`, max `30`) to wait
  event-driven until the worker finishes, needs attention, or advances a step
  instead of repeatedly polling every few seconds.
- `op="worker_steer"`: mid-flight `command="instruct"|"pause"|"resume"|"cancel"`
  (and optional `escalation_id`) with monotonic generation checking so stale
  plans drop immediately. `pause` immediately releases the desktop lease.
- `op="worker_stop"`: cancel the worker and release its lease.
- **Bidirectional escalation (`ask_executive`):** When a running worker needs
  conversation context, background tool lookups, or a decision, it calls
  `computer(op="ask_executive", question="...", context_summary="...")`, which
  releases its desktop lease first, enters `waiting_executive`, and pings its
  Executive session (`[computer-use escalation ...]`). Resolve the question with
  your tools/history and answer via
  `computer(op="worker_steer", worker_id="...", command="resume", instruction="...")`
  (or `command="cancel"`). Do not repeat actions the worker already executed.

## Safety & on-screen feedback

- **Blanket access & optional user block list:** Once the user has granted OS
  permissions to Local Operator Computer (Accessibility, and optionally Screen
  Recording), no per-app approval is needed — any non-restricted app is
  accessible automatically. Users can optionally block specific apps in
  **Settings → Computer** or via `lop computer blocklist add|remove|list`
  (stored in `<config_dir>/computer-use-policy.json`). Passing `app_ids` narrows
  scope for a call or worker — it never overrides the user block list or hard
  deny-list.
- **Ordinary app dialogs vs OS security surfaces:** Explicit user-requested
  dialogs inside ordinary apps — such as accepting an app's Terms & Conditions,
  EULA, or onboarding prompt (e.g. CapCut Terms of Service) — are normal allowed
  actions.
- **Non-overridable security deny-list & System Settings pane guard:** macOS
  SecurityAgent, LocalAuthentication, Keychain, Passwords, TCC/consent sheets,
  password managers (1Password, Bitwarden, KeePassXC, LastPass, Dashlane,
  NordPass, Proton Pass, Authy, Yubico), Windows UAC/Secure Desktop, Linux
  polkit/pinentry, `com.local-operator.computer`'s own controls, and password /
  Secure Input fields are always refused and cannot be unblocked. Ordinary macOS
  System Settings panes (Desktop & Dock, Appearance, Displays, Sound, Wi-Fi,
  Bluetooth, Keyboard, Trackpad, Notifications, Wallpaper, Battery, Focus,
  General, Date & Time, Language & Region, etc.) are allowed through normal
  computer control (and users can still add `com.apple.systempreferences` to
  their block list), while security/TCC/credential panes (Privacy & Security,
  Accessibility, Screen Recording, Input Monitoring, Full Disk Access, Touch ID
  & Password, Passwords, FileVault, Lock Screen, Login Password, Users & Groups)
  remain strictly denied.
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
