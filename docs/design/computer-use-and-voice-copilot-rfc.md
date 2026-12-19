# RFC: Local Operator Computer Use & Always-Ready Voice Copilot

**Status:** Locked Implementation RFC (operator-approved; architect & designer specs locked)  
**Date:** 2026-12-15  
**Target repos:** `damianvtran/local-operator` (backend/runtime/CLI/worker/Desktop API) and `damianvtran/local-operator-ui` (Electron desktop app + native macOS/Windows/Linux companion binaries & CI packaging)  
**Grounded against:** Local Operator `v0.124.4` (`com.local-operator`, Team ID `SHA2U6KT7V`), `local-operator-ui` (`v0.46.3` / `0.76.14`), the authoritative native UX spec (`Local-Operator-Computer-native-UX.md`), and an end-to-end architectural inspection of `/Applications/ChatGPT.app` + `Skydive.app` (`26.1213.1002518`, `com.openai.sky.dive`).

---

## Executive Summary

We inspected OpenAI's local `ChatGPT.app` and its bundled `Skydive.app` companion to understand how it achieves low-latency desktop computer use, continuous voice interaction, and smooth click-and-drag macOS permission onboarding — and why it feels disconnected from running agents.

**Key findings from inspecting `ChatGPT.app` / `Skydive.app`:**
1. **No ASAR for Skydive:** While `ChatGPT.app` (`com.openai.codex`) is an Electron app with `app.asar` (29 MB) and `webview.asar` (436 MB), **`Skydive.app` (`com.openai.sky.dive`) is a standalone 17 MB native arm64 Swift / SwiftUI / AppKit / Metal Mach-O application**, staged to `~/.codex/skydive/Skydive.app` with `cdhash` verification and paired with a 249 KB sandboxed `SMAppService` LaunchAgent (`SkydiveHelper.app`) for global Carbon hotkeys.
2. **Seven drivers of Skydive's speed:** Native Swift/Metal execution (zero Chromium/IPC tax), pre-warmed `LiveKitWebRTC` connections (`WebRTCReservation`), a single realtime WebRTC pipe (CoreAudio voice + `ScreenCaptureKit` → `IOSurface` → `VideoToolbox` H.264/HEVC video + SCTP `DataChannel` actions), batched + event-driven + diff-budgeted Accessibility queries (`AXUIElementCopyMultipleAttributeValues`, `AXObserver`, `AXEnablementAssertion`, line-budgeted AX diffs), low-level `CGEventPost`/`IOHIDPostEvent` input with instant human interruption (`PhysicalInputMonitor`), and non-activating Metal overlays excluded from captures via `SCContentFilter`.
3. **Click-and-drag macOS permission UX (`SkyPermissions`):** Opens `x-apple.systempreferences:com.apple.preference.security?Privacy_*`, tracks `com.apple.systempreferences`'s window frame, snaps a borderless floating accessory panel (`SystemSettingsAccessoryWindow` + `PermissionGuideArrowWindow`) directly beside System Settings, and exposes a draggable app icon (`DraggableApplicationView`) using native AppKit `NSDraggingSource` writing the `.app` bundle's `file://` URL (`NSPasteboardTypeURL`) so dropping it directly onto System Settings' Privacy & Security list registers the app in TCC — plus read-only preflight polling and automatic TCC Screen Recording restart survival (`--skydive-after-tcc-restart`).
4. **Why Skydive isn't integrated with running agents:** `ChatGPT.app` actually maintains **two disconnected tracks**: `Skydive.app` (which talks directly to OpenAI's realtime WebRTC backend and only speaks to `ChatGPT.app` over an ephemeral `/tmp/codex-skydive-*/settings.sock` for settings/auth) and `unified-computer-use` / `cua_repl` (a separate Rust `rmcp` + Node VM `kernel.js`/`trusted-worker.js` MCP server + `com.openai.sky.CUAService` per-app approvals).

**What this RFC specifies for Local Operator:**
Build **one unified cross-platform native Computer-Use Host (`Local Operator Computer`, bundle ID `com.local-operator.computer`)** across **macOS (Swift `Local Operator Computer.app`)**, **Windows (Rust Win32/UIA/WGC/WASAPI)**, and **Linux Mint / Cinnamon (Rust X11 `x11rb`/AT-SPI2 `zbus` + Wayland XDG Desktop Portal `ashpd`)**, packaged in CI via `after-pack.mjs` and narrow `build.mac.sign` entitlements, that eliminates ChatGPT/Skydive's two-track split:
- **First-class agent tool (`computer`) + fast steerable background worker (`ComputerUseWorker`):** Every running `lop` session (Desktop UI, TUI, `lop exec`, subagents, and E2E test suites) drives native apps, OS dialogs, and real browsers over the locked **`proto: 1` HTTP/1.1 loopback (`127.0.0.1:0`) RPC** discovered via `~/.local-operator/run/computer-use/host.json` (`0700`/`0600` atomic write), reusing `HeartbeatState`, `ui_browser` discovery patterns, `evaluation/protocol.py` exact `FrameGeometry` mapping, Guardrails per-action batch verification, and a `run_subagent`-backed steerable `ComputerUseWorker` with live trajectory peering (`from_step`/`to_step`/`tail`/`after_seq`) and mid-flight steering (`instruct`/`pause`/`resume`/`cancel`).
- **Strict least-privilege, zero idle recording & quiet `agent_tool` setup:** A 3-tier observation ladder (Tier 0: AX-only with **zero Screen Recording**; Tier 1: single-frame window-scoped screenshot with **no persistent stream**; Tier 2: explicit TTL-bounded stream lease, default 60s / max 300s, auto-torn-down on turn end/cancel/idle/interrupt), zero mic capture when listening is off, blanket app access once OS permissions are granted + optional user app block list (`computer-use-policy.json` v2) + hard non-overridable deny-list (SecurityAgent, LocalAuthentication, Keychain, System Settings, Passwords, password managers, TCC/consent sheets, UAC/Secure Desktop, polkit/pinentry, `AXSecureTextField` / `IsSecureEventInputEnabled()`, and the companion's own controls), instant human-input yield (`user_interrupted`), **no focus theft or unsolicited panels; a click-through agent cursor shows activity on supported Macs**, and preservation of **V7 ("voice never modifies policy or grants permissions")**.
- **Native click-and-drag macOS permission wizard (`LopPermissions`):** `304×244` floating accessory panel docked 24 pt right of System Settings with draggable staged `Local Operator Computer.app` tile (`NSDraggingSource` file URL), directional guide arrow, 250 ms read-only preflight polling, single-binary `--after-tcc-restart` survival (main Desktop UI stays open), and full `lop permissions status` (read-only) + `lop permissions wizard` integration.
- **Direct-only floating Mini Voice Copilot (`352×40` Liquid Glass pill + `#0D0E11` response card):** Top-center `352×40` radius-20 Liquid Glass pill with standalone waving-person motif (`src/renderer/src/assets/brand-mark.png`, no outer circle), configurable 2-key shortcut (`⌥Space` offered on macOS, `Ctrl+Space` on Windows/Linux, never colliding with Mini View's `⌘⌥⇧Space`), private control-key channel (`X-Local-Operator-Computer-Control-Key` + `invocation_source: "direct_ui"`), and a direct-only `#0D0E11` (90% fill, `#FFFFFF` opaque text) answer card 8 pt below the pill — bound directly to any running `lop` session via existing STT/TTS cascades and `Spoken:` summaries.

---

## Part 1: End-to-End Deconstruction of `ChatGPT.app` & `Skydive.app`

### 1.1 Bundle & Process Topology

Inspecting `/Applications/ChatGPT.app` and the live process tree reveals four distinct runtime layers:

| Component | Path / Bundle ID | Tech Stack | Role |
|---|---|---|---|
| **ChatGPT Desktop Host** | `/Applications/ChatGPT.app` (`com.openai.codex`) | Electron (`app.asar` 29 MB, `webview.asar` 436 MB, `.vite/build/*.js`) + native N-API addons (`native/sky.node`, `input-monitoring-permission.node`, `bare-modifier-monitor`, `dictation-ducking`, `shared-texture.node`, etc.) | Main UI, auth, Codex app-server orchestration, staging/launching Skydive, status item, PiP overlays |
| **Skydive Companion** | Bundled at `ChatGPT.app/Contents/Resources/Skydive.app` (symlinked as `Hyperdrive.app`); staged & run from `~/.codex/skydive/Skydive.app` (`com.openai.sky.dive`) | **17 MB pure native arm64 Swift / SwiftUI / AppKit / Metal Mach-O** + `LiveKitWebRTC.framework` (no ASAR, no Electron, `LSMinimumSystemVersion: 26.0`) | Standalone floating mini-composer, hands-free voice + realtime vision + desktop control copilot |
| **Skydive Shortcut Helper** | `Skydive.app/Contents/SharedSupport/SkydiveHelper.app` (`com.openai.sky.dive.agent`) | 249 KB **sandboxed** native Swift `LSUIElement` LaunchAgent registered via `SMAppService` (`Contents/Library/LaunchAgents/SkydiveHelper.plist`, Mach XPC `com.openai.sky.dive.agent`) | Global Carbon hotkey (`RegisterEventHotKey`) + `loginLaunch` without needing Input Monitoring TCC |
| **Codex Agent CUA Track** | `codex-cli/CodexCLI.app` + `cua_node/bin/node_repl` + `plugins/openai-bundled/plugins/{unified-computer-use,computer-use}` | Rust (`rmcp`) + Node VM (`kernel.js` + `trusted-worker.js`) + App Group `2DC432GLL2.com.openai.sky.CUAService` (`ComputerUseAppApprovals.json`) | Separate MCP-based computer-use runtime (`cua_repl`: `js`, `js_reset`, `turn_ended`) exposed to Codex/ChatGPT agents |

#### Why Skydive is staged to `~/.codex/skydive/Skydive.app`
Inspecting `app.asar`'s `.vite/build/early-bootstrap-916-*.js` shows a deliberate staging protocol:
1. Before launching or updating, `ChatGPT.app` checks `CFBundleVersion` and verifies the staged bundle's exact Mach-O code directory hash (`codesign --verify --deep --strict -R=cdhash H"<hash>"`) and Developer ID team requirement (`Team 2DC432GLL2`), recording a `receipt` file in `~/.codex/skydive/receipt`.
2. If Skydive is already running when `ChatGPT.app` updates, it sends `handoff: "update-if-idle"` (or defers the update if a session is active) and runs `--retire-agent` to cleanly rotate `SkydiveHelper.app`.
3. **Why this matters on macOS:** Staging to a stable user-local path with a dedicated `CFBundleIdentifier` (`com.openai.sky.dive`) and `SkydiveSupportsWorkspaceLaunch = true` decouples Skydive's process lifecycle and TCC privacy grants from Electron restarts and Sparkle app-bundle replacements.

### 1.2 Internal Swift Module Architecture of `Skydive.app`

Class and framework metadata inside `Skydive.app/Contents/MacOS/Skydive` reveals seven cleanly separated native Swift modules:

| Swift Module | Key Components | macOS Frameworks / APIs |
|---|---|---|
| **`SkydiveTransceiver`** | `TransceiverPeer`, `WebRTCReservation`, `DirectAudioDevice`, `ExternalScreenEncoder`, `ExternalScreenEncoderFactory`, `PreparedScreenEncoder`, `WarmupPicture`, `WebRTCTeardown`, `SkydiveDataChannel` | `LiveKitWebRTC.framework`, `VideoToolbox`, `CoreAudio`, `AVFAudio`, `IOSurface` |
| **`DesktopCapture`** | `DesktopRecording`, `ScreenVideoEncoder`, `ScreenAudioEncoder`, `ScreenAudioMixer`, `ScreenFrameRenderer`, `H264AnnexBSamples` | `ScreenCaptureKit` (`SCStream`, `SCContentFilter`, `SCStreamConfiguration`), `AVFoundation`, `CoreMedia`, `CoreVideo`, `CoreImage`, `ImageIO` |
| **`AccessibilitySupport`** | `AXEnablementAssertion`, `AXNotificationObserver`, `UIElementTreeInvalidationMonitor`, `UIElementTreeTransaction`, `SyntheticAppFocusEnforcer`, `SystemFocusStealPreventer`, `SystemFrontmostApplicationTracker`, `SystemFocusedUIElementObserver`, `WindowOrderingObserver`, `KeyWindowTracker`, `EventTap`, `UIRecorder` | `ApplicationServices` (`AXUIElementCopyMultipleAttributeValues`, `AXUIElementSetMessagingTimeout`, `AXObserverCreateWithInfoCallback`, `AXUIElementPerformAction`, `AXEnhancedUserInterface`, `AXManualAccessibility`) |
| **`ComputerUseCore`** | `AccessibilityNode`, `MutableAccessibilityNode`, `AccessibilityRenderingContext`, `AccessibilityTreePresentation`, `AccessibilityDifferenceLineBudgetExceeded` | Semantic tree representation & incremental diff engine |
| **`DesktopControl`** | `DesktopInput`, `DesktopText`, `IOHIDMouse`, `ClickPacing`, `LocalCommandExecutor`, `SkydiveActions`, `DesktopCanvasWindows`, `DesktopDrawingOverlay`, `InkCursor`, `InkMotion`, `PlatterGlassView`, `PointerHover` | `CoreGraphics` (`CGEventPost`, `CGEventPostToPid`, `CGEventKeyboardSetUnicodeString`, `CGEventCreateMouseEvent`, `CGEventCreateScrollWheelEvent2`), `IOKit` (`IOHIDPostEvent`), `Metal`, `QuartzCore` |
| **`SkyPermissions`** | `SystemSettingsAccessCoordinator`, `SystemSettingsApp`, `SystemSettingsAppObserver`, `SystemSettingsAccessoryWindow`, `SystemSettingsAccessoryWindowView`, `DraggableApplicationView`, `SystemSettingsAccessoryTransitionController`, `PermissionGuidePanel`, `PermissionGuideArrowWindow`, `PermissionSidebar`, `FullDiskAccessSettings` | `AppKit` (`NSDraggingSource`, `NSPasteboardItemDataProvider`, `NSPasteboardTypeURL`, `NSWorkspace`, `CGWindowListCopyWindowInfo`), `x-apple.systempreferences:` deep links |
| **`Skydive` (App Shell)** | `LauncherPanel`, `ComposerPanel`, `BlossomMetalRenderer`, `CanopyRenderer`, `DefaultMicrophone`, `MicrophoneMeter` (`SpeechEnvelope`), `PhysicalInputMonitor`, `UserInputInterruption`, `SecureInputFocus`, `AgentCursorView`, `SettingsSocket`, `CodexSettingsConnection`, `RemoteDesktopConnection` | `SwiftUI`, `AppKit`, `Metal` (`BlossomSurface.metal`, `DockMotionBlur.metal`, `SubmittedInk.metallib`), `Network` (`NWConnection`), `ServiceManagement` (`SMAppService`), `LightweightCodeRequirements` |

### 1.3 What Makes Skydive So Fast

Skydive's perceived speed is not one trick — it is the compounding effect of seven architectural choices:

1. **Zero-Electron Hot Path:** Capture, AX traversal, input synthesis, audio I/O, and floating HUD animations all run in one 17 MB native arm64 Swift process (~20–34 MB RSS observed live) with `CVDisplayLink`-synced Metal shaders. There is no Chromium renderer serialization, base64-over-IPC screenshot copying, or Node event-loop contention.
2. **Pre-Warmed WebRTC Connection (`WebRTCReservation`):** Before a user starts speaking or issuing a command, Skydive reserves a WebRTC peer connection and SDP answer (`Skydive WebRTC reservation v1`). When the user activates listening, audio and control frames flow immediately over an already-warm ICE/DTLS path instead of paying 400–1200 ms of TLS + ICE + session setup.
3. **Unified Multimodal Realtime Transport:** Voice audio (`DirectAudioDevice`), hardware-compressed H.264/HEVC screen frames (`ScreenCaptureKit` → `IOSurface` → `VideoToolbox` `ExternalScreenEncoder` with `WarmupPicture` and `fpsCap`), and action/AX JSON/protobuf messages (`SkydiveDataChannel` over SCTP) share one low-latency peer connection. The model hears speech, sees screen state, and streams actions continuously without waiting for per-click HTTP/SSE turn boundaries.
4. **Batched, Timeout-Bounded, Event-Driven, Diffed AX Reads:**
   - Uses `AXUIElementCopyMultipleAttributeValues` (batching role, title, value, frame, enabled, children in one Mach message per element instead of 6–10 sequential IPC calls).
   - Sets `AXUIElementSetMessagingTimeout` so a slow/hung desktop app cannot wedge the agent loop.
   - Subscribes via `AXObserver` (`UIElementTreeInvalidationMonitor` + `UIElementTreeTransaction`) to re-read only mutated subtrees.
   - Asserts `AXEnhancedUserInterface` and `AXManualAccessibility` (`AXEnablementAssertion` / `enableElectronAccessibility`) so Chromium/Electron/VS Code/Slack apps expose full Accessibility trees.
   - Emits **line-budgeted AX tree diffs** (`AccessibilityDifferenceLineBudgetExceeded`) instead of re-sending megabytes of static UI chrome each step.
5. **Direct Event Injection + Focus Discipline:** Dispatches mouse/scroll/Unicode typing directly through `CGEventPost`, `CGEventPostToPid`, `CGEventKeyboardSetUnicodeString`, and `IOHIDPostEvent`, with `SyntheticAppFocusEnforcer` + `SystemFocusStealPreventer` avoiding redundant app activation switches and `SecureInputFocus` respecting password fields.
6. **Zero-Friction Human Interruption (`PhysicalInputMonitor` + `UserInputInterruption`):** Rather than locking the user out or crashing mid-task, Skydive watches physical mouse, click/drag/scroll, and key/modifier events with tunable resume cooldowns ("Extra time before clicks and drag starts can resume after you move the mouse"). Touching the trackpad or pressing `Esc` yields instantly.
7. **On the Agent Track (`cua_repl`), Multi-Step Local Batching:** `cua_repl` runs a persistent Node VM (`kernel.js` + `trusted-worker.js`) so an agent writes one small script that inspects → clicks → waits for state → verifies locally, avoiding 5–10 LLM round-trips for routine UI workflows.

### 1.4 How Skydive's Click-and-Drag Permission Onboarding Works (`SkyPermissions`)

This UX solves one of macOS's ugliest friction points (navigating `+` in a Finder sheet to locate an app bundle):

```
┌──────────────────────────────┐  ┌─────────────────────────────────────────┐
│ SystemSettingsAccessoryWindow│  │  System Settings.app                    │
│ (non-activating floating     │  │  Privacy & Security › Accessibility     │
│  NSPanel snapped to Settings)│  │                                         │
│                              │  │  ┌───────────────────────────────────┐  │
│   ┌──────────────────────┐   │  │  │  [App]  Existing App       (●)   │  │
│   │  [Skydive Icon]      │───┼──┼──▶  Drop .app bundle URL here       │  │
│   │  Skydive             │   │  │  │  [Skydive] Skydive         (●)   │  │
│   └──────────────────────┘   │  │  └───────────────────────────────────┘  │
│   "Drag into System Settings"│  │  [+] [-]                                │
│   [PermissionGuideArrowWin]──┼──▶                                         │
└──────────────────────────────┘  └─────────────────────────────────────────┘
```

**Exact macOS mechanics verified in `SkyPermissions`:**
1. **Deep-link to the exact pane:** Calls `NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_<Slug>")!)`:
   - `Privacy_Accessibility`
   - `Privacy_ScreenCapture`
   - `Privacy_Microphone`
   - `Privacy_AllFiles` (Full Disk Access, optional)
2. **Track System Settings window geometry:** `SystemSettingsApp` + `SystemSettingsAppObserver` monitors `com.apple.systempreferences` (`NSRunningApplication` activation/termination + `CGWindowListCopyWindowInfo` for the Settings window's screen `CGRect`), smoothly animating `SystemSettingsAccessoryWindow` (via `SystemSettingsAccessoryTransitionController` / `SystemSettingsAccessoryTransitionOverlayWindow`) so it stays docked right beside System Settings, with `PermissionGuideArrowWindow` pointing directly into the pane.
3. **Native AppKit File-URL Drag (`DraggableApplicationView`):** Implements `NSDraggingSource` and `NSPasteboardItemDataProvider`. On mouse drag, it starts an `NSDraggingSession` carrying `Bundle.main.bundleURL as NSURL` (`NSPasteboard.PasteboardType.fileURL` / `public.file-url`) and a rendered snapshot of the app tile (`SnapshotDraggableApplicationView`).
4. **Why macOS accepts the drop:** System Settings' Privacy & Security list tables (`Accessibility`, `Screen & System Audio Recording`, `Input Monitoring`, `Full Disk Access`) natively accept `.app` bundle file-URL drops, registering the bundle's `CFBundleIdentifier` + designated code requirement in TCC immediately and flipping its toggle on (or adding it ready to toggle).
5. **Non-prompting live grant detection:** Polls read-only preflight APIs (`AXIsProcessTrusted()`, `CGPreflightScreenCaptureAccess()`, `AVCaptureDevice.authorizationStatus(for: .audio)`) — never triggering duplicate system alerts — and immediately advances the checklist when granted.
6. **Surviving macOS's Screen Recording "Quit & Reopen":** Granting Screen Recording causes TCC to prompt "Quit & Reopen" and send a termination request (`isPrivacySettingsTerminationRequest`). Skydive intercepts that transition by handing off a detached relaunch command:
   ```sh
   exec /usr/bin/open -g -n -a "$app" --args --skydive-after-tcc-restart
   ```
   so the app quietly reappears in the background right back on the permission wizard / active step.

### 1.5 Why Skydive Is Disconnected from Running Agents (The Architectural Gap We Must Avoid)

In `ChatGPT.app`:
- `Skydive.app` connects directly to OpenAI's realtime WebRTC server (`SkydiveTransceiver`) and runs **its own isolated conversation/session** (`AccountDatabase`, `PrimaryTaskStore`, `TransceiverConversation`).
- Its local UNIX socket (`/tmp/codex-skydive-*/settings.sock`) only exchanges settings schemas, shortcut bindings, auth identity, and launch/handoff signals with `ChatGPT.app`.
- Meanwhile, running Codex/ChatGPT agents have no local RPC to invoke Skydive's native Swift AX/capture/input engine or share its overlay/session state — they go through a separate `cua_repl` / `CUAService` stack.

**For Local Operator, this split would be a major mistake.** Local Operator's superpower is multi-session, multi-agent orchestration (`sessions`, `send`, `task`, `eval`, `browser`, `console`, `mcp`, Guardrails, `ask` approvals, `lop permissions`). Computer use and always-on voice MUST be **first-class capabilities of the `lop` harness itself**, usable identically by the user's voice copilot AND by any authorized running agent or E2E test runner.

---

## Part 2: RFC — Unified Computer Use & Voice Copilot for Local Operator

### 2.1 Goals & Non-Goals

#### Goals
1. **One native macOS Computer-Use Host (`Local Operator Computer.app`)** serving BOTH:
   - All `lop` agent sessions (Desktop UI, TUI, `lop exec`, subagents, E2E QA suites) via a first-class **`computer` tool**, AND
   - An always-ready **Mini Voice Copilot** (floating pill / panel with toggleable continuous listening, live transcription, spoken replies, and live visual desktop feedback).
2. **Proper, least-privilege macOS permissions & zero unnecessary Screen Recording:**
   - Never hold `SCStream` open while idle.
   - Prefer AX-only (`Tier 0`, zero Screen Recording) and single-frame `SCScreenshotManager` (`Tier 1`, no persistent stream) over continuous video (`Tier 2`, bounded lease only).
   - Never open the microphone when Listening Mode is OFF.
   - Enforce per-app allow/deny policy and Secure Input protection inside the native daemon (fail-closed).
3. **Click-and-drag macOS permission onboarding (`LopPermissions`):**
   - Floating accessory panel snapped beside System Settings with a draggable `Local Operator Computer.app` icon, read-only preflight polling, TCC restart survival, and `lop permissions status` / `lop permissions wizard` integration.
4. **Preserve Local Operator's existing invariants & infrastructure:**
   - Reuse `ui_browser` / `ui_console` discovery & auth pattern (`HeartbeatState`, `0600` `host.json`, bearer `session_key`, `HostClient`).
   - Reuse `local_operator/evaluation/protocol.py` canonical action schema (`click`, `double_click`, `drag`, `type`, `key`, `paste_text`, `scroll`, `wait`).
   - Reuse `local_operator/stt/cascade.py`, `local_operator/tts/cascade.py`, and `local_operator/voice/summary_note.py` (`Spoken:` summary) so voice works across every configured provider (Radient, ElevenLabs, OpenAI, Groq) with zero 6.5 GB local model RAM tax.
   - Preserve **V7 ("voice never approves")** and **V13 ("voice refuses while an approval card is pending")** — destructive/gated actions require explicit operator authority (UI click or Touch ID via `local_operator/operator/macos/keyagent.py`), never voice-inferred consent.
   - Keep `browser` (CDP) as the primary tool for web DOM work; use `computer` for native macOS apps, OS dialogs, and real-browser E2E testing where native OS interaction is genuinely needed.

#### Non-Goals (Initial Rollout)
- Shipping a multi-gigabyte local STT/TTS/VLM model inside `Local Operator.app` (initial rollout uses the existing STT/TTS cascades + tiny on-device VAD).
- Bypassing OS privacy/security boundaries (macOS TCC, Secure Input, FileVault, Gatekeeper, Windows UAC/Secure Desktop, Linux polkit/Wayland portals) — all access is strictly user-granted, revocable, and transparent.
- Replacing the `browser` tool for ordinary web tasks (CDP stays faster, focus-safe, and background-capable).
- Opening companion panels, speaking, moving the user's pointer or stealing focus to signal activity. The agent cursor is visual feedback only; never synthesize clicks to make an action visible.

---

### 2.2 Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Any Local Operator Agent / Surface                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Desktop UI   │  │ TUI (lop)    │  │ lop exec /   │  │ Subagents &      │  │
│  │ Sessions     │  │ Sessions     │  │ E2E QA Runs  │  │ Eval Harnesses   │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         └─────────────────┴─────────────────┴───────────────────┘            │
│                                     │                                        │
│                    `computer` builtin tool + `ComputerUseWorker`             │
│                    + Guardrails per-action batch gate + Signed App Policy    │
│                                     │                                        │
│    Authenticated HTTP/1.1 Loopback `127.0.0.1:0` (`run/computer-use/host.json`)
│    Headers: X-Local-Operator-Computer-Key + X-Local-Operator-Computer-Instance
│    Direct-UI only: + X-Local-Operator-Computer-Control-Key (403 for agents)  │
└─────────────────────────────────────┼────────────────────────────────────────┘
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Local Operator Computer (`com.local-operator.computer`, `proto: 1`)         │
│  macOS: Native arm64/x64 Swift/AppKit (`Local Operator Computer.app`)        │
│  Windows: Native Rust Win32 / UIA / WGC / WASAPI (`local-operator-computer`) │
│  Linux Mint/Cinnamon: Native Rust X11 (`x11rb`)/AT-SPI2 (`zbus`) + Wayland   │
│  XDG Desktop Portal (`ashpd`)                                                │
│                                                                              │
│  ┌─────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐  │
│  │ Loopback HTTP/1.1   │  │ Observation Engine   │  │ Action & Safety     │  │
│  │ - 127.0.0.1:0 only  │  │ - Tier 0: AX/UIA/    │  │ - Semantic AX first │  │
│  │ - Constant-time key │  │   AT-SPI2 + diffs    │  │ - Native input post │  │
│  │ - Private control   │  │ - Tier 1: single-shot│  │ - PhysicalInputMon  │  │
│  │   token for UI ops  │  │   window screenshot  │  │   (instant yield)   │  │
│  │ - Single-writer     │  │ - Tier 2: TTL-bounded│  │ - Hard deny-list +  │  │
│  │   desktop lease     │  │   stream (60s/300s)  │  │   SecureInput guard │  │
│  │ - 15s heartbeat     │  │ - Exact FrameGeometry│  │ - --lo-computer-    │  │
│  └─────────────────────┘  └──────────────────────┘  │   probe CLI flag    │  │
│                                                     └─────────────────────┘  │
│  ┌─────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐  │
│  │ LopPermissions      │  │ Strict Source Gate   │  │ Direct Voice Pill   │  │
│  │ - 304×244 accessory │  │ - agent_tool: cursor │  │ - 352×40 top-center │  │
│  │   panel (24pt right)│  │   only; no focus or  │  │   Liquid Glass pill │  │
│  │ - Draggable .app    │  │   audio feedback     │  │ - brand-mark.png    │  │
│  │   NSDraggingSource  │  │ - direct_ui + control│  │   (standalone mark) │  │
│  │ - 250ms preflight   │  │   key: pill + answer │  │ - #0D0E11 90% card  │  │
│  │ - --after-tcc-      │  │   card only          │  │ - ⌥Space / Ctrl+Spc │  │
│  │   restart survival  │  │                      │  │ - Mic OFF default   │  │
│  └─────────────────────┘  └──────────────────────┘  └─────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

#### Cross-Platform Companion Matrix & CI Packaging (`local-operator-ui`)

| Platform | Binary / Bundle | Accessibility (Tier 0) | Capture (Tier 1 / 2) | Input & Human Yield | Voice & Hotkey | CI Packaging & Signing |
|---|---|---|---|---|---|---|
| **macOS 14+** | `Local Operator Computer.app` (SwiftPM native arm64/x64, `com.local-operator.computer`, single binary) | `AXUIElementCopyMultipleAttributeValues`, `AXObserver`, `AXEnhancedUserInterface` | `SCScreenshotManager` (Tier 1), TTL-bounded `SCStream` (Tier 2) | `AXUIElementPerformAction`, `CGEventPost`, `PhysicalInputMonitor`, `IsSecureEventInputEnabled` | `AVAudioEngine` VoiceProcessingIO (off by default), configurable 2-key hotkey (`⌥Space` offered; `⌃Space` option; never collides with Mini View `⌘⌥⇧Space`) | Built in CI, staged into `Contents/Helpers/Local Operator Computer.app` by `after-pack.mjs`, signed with narrow `build.mac.sign` entitlements (hardened runtime, audio-input only where needed, no broad JIT/debugger), staged to `~/.local/share/lop/computer/Local Operator Computer.app` with `cdhash` check |
| **Windows 10/11** | `local-operator-computer.exe` (Rust native x64/arm64) | Windows UI Automation (`IUIAutomation` via `windows` crate) | Windows.Graphics.Capture (`WGC`) single-frame & bounded stream | Win32 `SendInput`, low-level physical input monitor, UAC / Secure Desktop hard refusal | WASAPI capture (off by default), `RegisterHotKey` (`Ctrl+Space` offered; never claims `Alt+Space`) | Built via `cargo build --release`, bundled into `resources/computer/` by `after-pack.mjs`, Authenticode-signed alongside Electron app |
| **Linux Mint / Cinnamon (X11 + Wayland)** | `local-operator-computer` (Rust native x64/arm64) | AT-SPI2 over D-Bus (`zbus`) | X11 `x11rb` window/screen capture; Wayland `ashpd` XDG Desktop Portal Screenshot/ScreenCast | X11 `XTest` (`x11rb`) / Wayland `RemoteDesktop` portal (`ashpd`), polkit/pinentry hard refusal | PipeWire/ALSA capture (off by default), X11 grab / Wayland GlobalShortcuts portal (`Ctrl+Space` offered; never claims `Alt+Space`) | Built via `cargo build --release`, bundled into `resources/computer/` by `after-pack.mjs` for `.deb`/AppImage |

Every native binary MUST implement `--lo-computer-probe`: prints `LOCAL_OPERATOR_COMPUTER_PROBE {"ok":true,"proto":1,"platform":"...","arch":"...","bundle_id":"com.local-operator.computer","version":"..."}` and exits 0 without creating windows, registering hotkeys, or triggering OS permission prompts.

### 2.3 Key Architectural Decision: Dedicated Signed `.app` Companion vs Electron N-API Addon

| Criterion | **Option A (Recommended): Dedicated `Local Operator Computer.app`** | Option B: N-API addon inside `Local Operator.app` |
|---|---|---|
| **Works from TUI / `lop exec` / E2E QA without Electron UI open?** | **Yes** — lightweight (~25 MB RSS) background daemon auto-launched on demand | No — requires full 300+ MB Electron app running |
| **TCC Identity & Python Update Stability** | **Clean & permanent** (`com.local-operator.computer`, Developer ID `SHA2U6KT7V`). Independent of `Local Operator.lopruntime` Python rebuilds! | Tied to `com.local-operator` (main Electron app) |
| **Screen Recording "Quit & Reopen" Blast Radius** | Restarts only the tiny companion (~300 ms); **open Desktop UI tabs & sessions stay untouched** | Kills & restarts the entire Electron Desktop App |
| **Drag-to-Settings UX** | **First-class** — real `.app` bundle with crisp icon, native AppKit `NSPanel` tracking System Settings with zero Chromium focus glitches | Awkward from Electron (`BrowserWindow` z-order/non-activating quirks alongside System Settings) |
| **Visual Overlays (Agent Cursor / Highlight / Stop Pill)** | Native AppKit `NSPanel` (`.nonactivatingPanel`, `.ignoresMouseEvents`, Metal-backed) excluded cleanly from `SCContentFilter` | Requires multiple transparent Chromium windows (high GPU/RAM cost) |
| **Packaging & Signing** | Built via SwiftPM in CI, embedded in `Local Operator.app/Contents/Helpers/`, signed + notarized with existing `SHA2U6KT7V` cert, staged to `~/.local/share/lop/computer/Local Operator Computer.app` with `cdhash` check (also downloadable standalone via `lop computer install` for TUI-only users!) | Simpler CI (one bundle), still needs native build + signing |

**Decision:** Adopt **Option A (`Local Operator Computer.app`)**. It matches the single best architectural decision Skydive made (native Swift companion staged to a stable path with its own signed bundle ID) while fixing Skydive's biggest limitation by exposing a first-class authenticated local RPC daemon to every `lop` runtime.

---

### 2.4 Strict Privacy, Permissions & Zero-Idle-Recording Contract

Addressing Damian's explicit requirement: *"obviously, the permissions need to be proper. It shouldn't be screen recording when it doesn't need to."*

#### 1. Three-Tier Observation Ladder (Least Privilege by Default)

| Tier | Mechanism | macOS Permission Needed | Purple Screen-Recording Dot? | Default Usage |
|---|---|---|---|---|
| **Tier 0: Semantic AX** | `NSWorkspace` + `CGWindowListCopyWindowInfo` (bounds/owner/title) + `AXUIElementCopyMultipleAttributeValues` + `AXObserver` + line-budgeted AX tree diff | **Accessibility only** | **Never** | Default for `observe(mode="ax")` / `observe(mode="ax_diff")`, clicking/filling native UI, checking dialog state |
| **Tier 1: Single-Shot Frame** | `SCScreenshotManager.captureImage(contentFilter:configuration:)` (macOS 14+) scoped to either a single target window (`desktopIndependentWindow:`) or display, excluding Local Operator's own overlay windows | Accessibility + **Screen Recording** | **Transient / none persisted** — zero `SCStream` kept running | Default for visual verification, canvas/WebGL/non-AX UI, E2E screenshot assertions |
| **Tier 2: Bounded Live Stream** | `SCStream` → `IOSurface` → hardware H.264/HEVC (`VideoToolbox`) with strict `fps_cap` (default 1–2 fps for VLM, up to 5 fps for realtime voice-vision) and hard lease TTL (default 60s, max 300s) | Accessibility + **Screen Recording** | **Yes — ONLY while active lease is held** | Opt-in ONLY for Realtime Voice+Vision mode (Phase 4) or explicit E2E video capture (`record_start`/`record_stop`) |

**Hard invariants enforced in Swift (`ObservationEngine`):**
- `SCStream` MUST be `nil` (fully stopped via `stopCapture()`) whenever no active Tier 2 lease exists.
- Any lease termination — `lease.release`, turn completion hook (mirroring `turn_ended`), idle timeout (default 30s without RPC), client PID exit (`kqueue`/`DispatchSourceProcess`), or user emergency stop (`Esc` / Stop Pill / Stop Hotkey) — synchronously stops `SCStream` and tears down the capture filter.
- `AVAudioEngine` / CoreAudio input device MUST be completely stopped & released when Listening Mode is OFF (zero ambient mic capture, zero orange indicator dot).

#### 2. Blanket Access, User App Block List & Hard Sensitive-Surface Policy
Stored at `~/.local-operator/computer-use-policy.json` (`0600`, `{"version": 2, "blocked_apps": [...]}`), never modifiable by voice input (V7) or untrusted agent prompts:
- **Blanket app access once OS permissions are granted:** Mirroring Skydive, once the user grants Local Operator Computer OS permissions (Accessibility, and optionally Screen Recording), no per-app approval prompts are required to automate non-restricted desktop apps.
- **Optional user app block list:** Users can block specific bundle/process IDs in **Settings → Computer** or via `lop computer blocklist add|remove|list`. Corrupt or symlinked policy files fail closed (`policy_denied`) so corruption can never bypass a user's block list.
- **Hard non-overridable security deny-list (cannot be unblocked or automated):**
  - `com.apple.SecurityAgent`, `com.apple.LocalAuthentication.UIAgent`, `com.apple.LocalAuthenticationRemoteService`, `com.apple.UserNotificationCenter`, `com.apple.systempreferences` / `com.apple.systemsettings`, `com.apple.keychainaccess`, `com.apple.passwords`, password managers (`com.1password.*`, `com.bitwarden.desktop`, `org.keepassxc.keepassxc`, `com.lastpass.lastpass`, `com.dashlane.*`), `com.local-operator.computer` itself, Windows UAC/Secure Desktop, and Linux polkit/pinentry.
- **Secure Input guard:** Before dispatching any `type`/`key`/`paste_text`, the daemon and policy layer check `IsSecureEventInputEnabled()` and `AXSecureTextField` / redacted nodes — refusing to inject or read password fields.
- **Narrowing-only `app_ids`:** Passing `app_ids` on a tool call or worker narrows execution to that subset without ever overriding the user block list or hard deny-list.

#### 3. Integration with Existing `lop permissions`
Extend `local_operator/permissions_cli.py` and `guide://permissions`:
- `lop permissions status` remains strictly **read-only and non-prompting**, adding a `Computer Use Companion` section showing:
  - Bundle path (`~/.local/share/lop/computer/Local Operator Computer.app`) + `cdhash` verification status
  - `Accessibility`: `granted` / `denied` (preflight via `AXIsProcessTrusted()`)
  - `Screen Recording`: `granted` / `denied` (preflight via `CGPreflightScreenCaptureAccess()`)
  - `Microphone`: `granted` / `denied` / `not_determined` (`AVCaptureDevice.authorizationStatus(for: .audio)`)
- `lop permissions wizard` (and a button in Desktop UI Settings → Permissions / Computer Use) launches `Local Operator Computer.app --permissions-wizard` to open the click-and-drag onboarding flow.

---

### 2.5 Click-and-Drag Permission Onboarding UX (`LopPermissions` Specification — Locked)

Grounded in `Local-Operator-Computer-native-UX.md` §3:

1. **Progressive, Deliberate-Setup-Only Checklist:**
   - Step 1: **Accessibility** *(required for zero-recording AX desktop control)* → `AXIsProcessTrusted()`, deep-links `x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility`. On grant, offers **Finish setup** (AX-only) or **Enable screenshots** (never auto-opens another pane).
   - Step 2: **Screen & System Audio Recording** *(optional — needed only for Tier 1/2 screenshots; copy: "Optional. Allow screenshots when needed. This won’t start a recording.")* → `CGPreflightScreenCaptureAccess()`, deep-links `Privacy_ScreenCapture`.
   - Step 3: **Microphone** *(only on deliberate voice enable)* → `AVCaptureDevice.authorizationStatus(for: .audio)` then `requestAccess(for: .audio)` only if undetermined (replaces drag tile, no arrow).
2. **Docked `SystemSettingsAccessoryWindow` (`304×244`, radius 16, 16 padding):**
   - Floating non-activating `NSPanel` using the same Liquid Glass / vibrancy material as the pill, tracking `com.apple.systempreferences` by PID and Quartz window bounds (converted to AppKit Y-up once, clamped inside `visibleFrame.insetBy(dx:12, dy:12)`).
   - Docks **24 pt to the right** of System Settings (nearer the content list), top + 56 downward; mirrors left if right lacks 340 pt; tries below/above; otherwise detaches cleanly with Finder fallback and no arrow. Suspends docking when hidden, minimized, or unfocused.
   - Content stack (272 wide): Title (15 semibold, 24 h), 2-line explanation (13 regular/18, 36 h), `DraggableApplicationView` (`272×64`, radius 12, primary wash 6%, actual staged 40×40 app icon + "Local Operator Computer" / "Drag this icon to the list."), helper caption ("Then turn on Local Operator Computer." → checkmark + "Access granted"), and actions ("Show in Finder" + "Not now").
3. **Drag Implementation (`NSDraggingSource`) & Guide Arrow:**
   - Initiates copy-only `NSDraggingItem(pasteboardWriter: Bundle.main.bundleURL as NSURL)` from the staged `com.local-operator.computer` bundle with a 44 pt icon preview (source dims to 55%). Keyboard fallback: Enter on tile reveals the staged `.app` in Finder for the `+` button.
   - `PermissionGuideArrowWindow`: clear, click-through, accessibility-hidden `16×16` arrow centered in the 24 pt gap (nudges 2 pt once unless Reduce Motion is on).
4. **Live Read-Only Preflight Polling & Single-Binary `--after-tcc-restart`:**
   - Polls read-only preflight APIs every **250 ms** while visible (stops on close; zero prompts, screenshots, streams, or audio).
   - Before TCC Screen Recording quit-and-reopen, saves only the wizard step (never an active lease), displays **"Restarting Local Operator Computer only — your main app stays open"**, and relaunches via `--after-tcc-restart` without touching `Local Operator.app`.

---

### 2.6 First-Class Agent Integration: Locked `proto: 1` RPC, `computer` Tool & Steerable `ComputerUseWorker`

#### Discovery & Transport (`<config_dir>/run/computer-use/host.json`, dir `0700`, file `0600`, atomic temp+rename)
```json
{
  "host": "computer",
  "proto": 1,
  "instance_id": "<uuid>",
  "pid": 41290,
  "port": 54321,
  "session_key": "<64 lowercase hex chars>",
  "platform": "darwin",
  "arch": "arm64",
  "app_version": "0.1.0",
  "bundle_id": "com.local-operator.computer",
  "started_at": 1797350000.0,
  "heartbeat_at": 1797350015.0,
  "capabilities": ["ax","ax_diff","window_screenshot","input","batch","lease","permissions_guide","hud","voice"]
}
```
- **Transport:** HTTP/1.1 bound strictly to `127.0.0.1:0` (OS-assigned ephemeral port). No CORS, no redirects, no external binds. Heartbeat every 15 s, stale after 45 s, removed on graceful shutdown.
- **Auth Headers (every endpoint including `GET /health`):**
  - `X-Local-Operator-Computer-Key: <session_key>` (constant-time compare)
  - `X-Local-Operator-Computer-Instance: <instance_id>` (except `GET /health`, which returns `instance_id` for pinning)
- **Private Direct-Control Channel:** `/hud/show`, `/hud/hide`, `/hud/display`, `/voice/toggle`, `/restart`, and `open: true` on `/permissions/guide` require BOTH `X-Local-Operator-Computer-Control-Key` (process-bound private token) AND `invocation_source: "direct_ui"`. Any `agent_tool` call or missing control key returns HTTP 403 `source_forbidden` with **zero windows and zero focus changes**.
- **Wire Envelope (`POST`, `application/json`, max 16 MiB, reject unknown top-level fields, duplicate keys, non-finite numbers):**
  - Request: `{"proto":1,"request_id":"<uuid>","invocation_source":"agent_tool|direct_ui","session_id":"<id>","turn_id":"<id|null>","worker_id":"<id|null>","lease_id":"<id|null>","params":{...}}`
  - Success: `{"proto":1,"instance_id":"<uuid>","request_id":"<uuid>","ok":true,"result":{...}}`
  - Error: `{"proto":1,"instance_id":"<uuid>","request_id":"<uuid>","ok":false,"error":{"code":"<code>","message":"<msg>","retryable":true|false,"details":{...}}}`
  - `GET /health`: bare JSON `{"proto":1,"ok":true,"host":"computer","instance_id":"<uuid>","ready":true}`.
- **Optional cursor label:** Only `/apps` launch/focus, `/observe`, `/act` and `/batch` may carry `X-Lop-Cursor-Intent` (standard base64 of UTF-8; ≤80 Unicode scalars / 320 bytes, no controls or bidi overrides). The source is the redacted public `i` for this call, never the action payload, worker goal, window title or reasoning. It is inert display text, not authorization. Older hosts ignore it; missing or invalid labels use native action descriptions without changing the strict JSON envelope.
- **No-Replay Safety:** `ComputerHostClient` rediscovers ONLY on definite pre-delivery failures (`HostPreDeliveryFailure`) and NEVER replays mutating actions (`/act`, `/batch`, `/lease`, `/apps` focus/launch) after a request may have been delivered. Agent tool calls unconditionally stamp `invocation_source="agent_tool"`. `status` is strictly read-only and never auto-launches the companion.

#### Exact `FrameGeometry` & Action Contract (Unified with `evaluation/protocol.py`)
- Element refs are strictly `e1`, `e2`, ... (no `@` prefix); retired IDs are never reused within a host-generation/target scope; AX diffs apply `removed` then upsert `nodes` and fall back cleanly to `kind: "full"` on cache miss, target change, or budget overflow.
- **Exact coordinate mapping rule (`model_visible` `mv` → `native` `nat`, `c` in `0..mv-1`):**
  - `c == 0` → `0`; `c == mv - 1` → `nat - 1`; else `(c * nat) // mv`. Out-of-bounds (`< 0` or `>= mv`) rejected.
  - Golden vector (`800×500 → 1600×1000`): `(0,0)→(0,0)`, `(400,250)→(800,500)`, `(798,498)→(1596,996)`, **`(799,499)→(1599,999)`**.
- **Canonical keys:** `meta`, `ctrl`, `alt`, `shift`, `enter`, `esc`, `tab`, `space`, `backspace`, `delete`, arrows, `f1`–`f24`, single ASCII — explicitly rejects `cmd`/`command`.

#### `computer` Tool Surface, Per-Action Guardrails & Steerable `ComputerUseWorker`
- Single deferred builtin tool `computer` with required top-level `op`:
  `status`, `apps`, `observe`, `act`, `batch`, `lease_acquire`, `lease_release`, `permissions_guide`, `worker_start`, `worker_status`, `worker_steer`, `worker_stop`.
- **Per-Action Guardrails & Policy for `batch`:** Every concrete action inside `batch` is validated against `ComputerPolicyStore` (hard non-overridable deny-list + user block list + narrowing `app_ids`) AND checked through the harness Guardrails + approval seam BEFORE dispatch. `computer` is included in `guardrails/check.py`'s `_EXECUTING_TOOLS` credential scan. On mid-batch failure, execution stops at the first failed action and returns the truthful partial receipt (`{receipts, completed, failed_index, remaining}`).
- **Bounded Image Evidence:** Tier 1 screenshot `Frame` payloads are decoded into bounded `ImageContent` (never raw base64 dumped into tool text or JSONL trajectories; trajectories store screenshot artifact references only).
- **Steerable `ComputerUseWorker` (`run_subagent`-backed):**
  - `worker_start` spawns a fast background child session via `harness.subagent.run_subagent` with a code-defined `profile_override` and `ChildSurface` restricted strictly to non-recursive `computer` ops (`status`, `apps`, `observe`, `act`, `batch`, `lease_acquire`, `lease_release`), tuned for AX-first diffs, safe batching, event-driven `wait_until`, and single-shot screenshots only when AX is insufficient.
  - `worker_status` supports live trajectory peering (`from_step`, `to_step`, `tail`, `after_seq`) reading append-only redacted JSONL (`<session_dir>/computer-use/<worker_id>.jsonl`) alongside live state (`starting|running|paused|waiting_approval|interrupted|completed|failed|cancelled`).
  - `worker_steer` supports mid-flight `instruct`, `pause`, `resume`, `cancel` with a monotonic command generation checked before every action so stale plans drop immediately (`pause` releases the lease immediately; `cancel` cancels the job and releases the lease).
  - Session turn-end, cancellation, and disposal hooks guarantee automatic lease release and worker cleanup.
  - Desktop API routes (`/v1/desktop/computer/status`, `/v1/desktop/computer/blocklist`, `/v1/desktop/computer/apps`, `/v1/desktop/computer/permissions/guide`, `/v1/desktop/computer/workers`) expose read-only status/apps, user block-list management, OS permission onboarding, and live worker peering/steering to `local-operator-ui`.
  - `POST /v1/desktop/computer/session` probes or get-or-creates one durable local shortcut session per config root and conservative UI `binding`. Its result carries `session_id`, `binding`, `created`, `replayed`, plus the additive cache identity `root_key` and `revision`. `root_key` is the full SHA-256 of the resolved config root, stable across relay URL/token changes and never a literal path, secret, or authorization boundary. `revision` is a fresh opaque value persisted with each create generation's `request_id`; receipt replay retains it, while confirmed deletion/replacement never reuses it. The UI keys its revocable cache by `(root_key, binding, revision)`. A fresh `create=false` probe returns `session_id=null` and may return `revision=''` with zero writes; a deleted-record probe returns null with the old revision and also writes nothing, allowing the later ensure to revoke and replace that generation. Record reuse is `created=false, replayed=false`; only an actual create-receipt replay sets `replayed=true`.

---

### 2.7 Floating Mini Copilot & Continuous Voice Listening Mode (Locked UX Spec)

Grounded in `Local-Operator-Computer-native-UX.md` §§1–2:

#### User Experience
1. **Top-Center `352×40` Liquid Glass Pill (Direct-Summon Only):**
   - Borderless clear non-activating `NSPanel` (`W = min(352, V.width - 24)`, `40` high, radius `20`), centered horizontally `8 pt` below the active display's top safe area.
   - macOS 26+: single `NSGlassEffectView` (`.regular`, radius 20); macOS 14–15: `NSVisualEffectView` (`.hudWindow`, `.behindWindow`) with 1-px inner white 18% stroke; solid fallback (`#191B20` dark / `#F4F5F7` light) under Reduce Transparency or Increase Contrast; Windows/Linux solid dark palette with 1-px white 12% inner edge.
   - **Standalone Waving-Person Mark:** Direct template mask of `src/renderer/src/assets/brand-mark.png` at `(12,12) 16×16` — **no outer circle/disk, outline, shadow, or tap action** (accessibility-hidden).
   - **Single-Row Input + Truthful Mic + Conditional Stop:** Field `(36,4) 272×32` ("Ask or give an instruction…" → "Steer this task…" when busy, contracting to 232 when Stop appears at `(276,4) 32×32`), Mic toggle `(316,4) 32×32` (OFF by default, `mic.slash` → `mic.fill` → `waveform` only when audio capture is genuinely open).
   - **Configurable 2-Key Shortcut:** Offers **`⌥Space`** on macOS (`⌃Space` explicit option; never auto-fallback to 3-key `⌃⌥Space`), **`Ctrl+Space`** on Windows/Linux (never claims `Alt+Space`). Independent from Desktop Mini View's `⌘⌥⇧Space`, with live collision validation and companion-callback delivery test in Settings → Computer → Shortcut.
   - **Emergency Stop (`⌘.` / `Esc`):** `⌘.` cancels active work, releases held inputs and desktop lease, and stops capture/mic/playback even when the pill is not key.
2. **Direct-Only `#0D0E11` Response Card (`invocation_source == "direct_ui"` ONLY):**
   - Non-key, non-main panel centered **8 pt below** the pill, same width `W`, radius 12, `#0D0E11` at 90% fill (opaque `#0D0E11` fallback if contrast check fails), 1-px inner `rgba(255,255,255,0.12)` border, opaque `#FFFFFF` text (1–3 lines: 44/64/84 high; 12 pt step status line while running).
   - Auto-dismisses 8 s after final text or speech playback completes (suspended on hover/focus); errors persist with a recovery action.
   - **Agent feedback:** On supported Macs, actions and observations show a click-through cursor without taking focus. No companion panels or speech. Status, setup, permission errors and interruption stay quiet.
3. **Voice Pipeline (Reuses Existing Cascades + V7/V13 Invariants):**
   - CoreAudio / WASAPI / PipeWire capture with hardware AEC + on-device VAD + barge-in TTS cancel (mic completely closed when Listening is OFF).
   - Routes utterances through Local Operator's `/v1/desktop/voice/utterance`, `stt/cascade.py`, `tts/cascade.py`, `/v1/desktop/voice/speech`, and `Spoken:` summary loop into the bound `lop` session (supporting mid-turn steering).
   - **Strict V7 & V13:** Voice transcripts can *never* approve a pending `ask`, modify the Computer block list / policy, or bypass destructive tool gates.

---

## Part 3: Realistic Agent-Team Delivery Plan (~1–2 Days Total with Parallel Subagents)

Designed for parallel `lopdev` specialist subagents (backend coder, macOS Swift coder, Windows/Linux Rust coder, Electron UI/packaging coder, and concurrent reviewer + designer waves):

### Phase 0 — Locked Wire Contract & Design Handoff (~1–2 hours, DONE)
- Locked `proto: 1` HTTP/1.1 loopback contract (`host.json`, headers, private control-key channel, exact `FrameGeometry` mapping, canonical keys, error codes) and `Local-Operator-Computer-native-UX.md`.

### Phase 1 — Parallel Core Implementation (~4–6 hours concurrent across 3 workstreams)
- **Workstream A (Backend `local-operator` — ~3–4 hours):** `local_operator/computer_use/` (`state.py`, `protocol.py`, `backend.py`, `policy.py`, `trajectory.py`, `worker.py`, `tool.py`, `cli.py`), harness registration (`registry.py`, `builtin.py`, `deferral.py`, `tool_docs.py`, `guides/computer/GUIDE.md`, `session.py` reconcile + turn/cancel/dispose lease cleanup), `guardrails/check.py` credential scan, `permissions_cli.py` companion status + wizard, Desktop API `/v1/desktop/computer/*`, and full pytest contract/worker/policy suite.
- **Workstream B (macOS Native Swift `Local Operator Computer.app` — ~4–6 hours):** SwiftPM package implementing `proto: 1` loopback server, Tier 0 AX batched/diff engine, Tier 1 `SCScreenshotManager`, Tier 2 TTL-bounded `SCStream`, `PhysicalInputMonitor` + `SecureInput` guard, `LopPermissions` `304×244` drag-to-Settings panel + `--after-tcc-restart`, `352×40` Liquid Glass pill + `#0D0E11` answer card, and `--lo-computer-probe`.
- **Workstream C (Windows & Linux Mint Rust Companion + Electron Packaging — ~4–6 hours):** Rust `local-operator-computer` crate (Windows Win32/UIA/WGC/WASAPI + Linux Mint/Cinnamon X11 `x11rb`/AT-SPI2 `zbus` + Wayland `ashpd` portals + `--lo-computer-probe`), `after-pack.mjs` multi-platform bundling, narrow `build.mac.sign` entitlements, and Desktop UI Settings → Computer (shortcut recorder/tester, app block list, live worker peering).

### Phase 2 — Real-Path Cross-Repo Integration, Visual & Security QA (~3–4 hours)
- Wave 1 concurrent independent `reviewer` (code diff + real-path QA) and `designer` (native frames on 1×/2×, light/dark, Reduce Transparency/Motion, `agent_tool` quiet setup/error negative controls, drag-to-Settings dock & fallback).
- Single batched remediation commit + Wave 2 focused delta verification.

### Phase 3 — Release & Optional Realtime Voice Fast Path (~2–4 hours follow-on)
- CI build/signing verification across macOS/Windows/Linux targets, release cut, and opt-in Realtime WebRTC/WS voice transport bridged through the identical `computer` tool and Guardrails seam.

---

## Part 4: Locked Operator Decisions

1. **Bundle identity & cross-platform distribution:** Dedicated `Local Operator Computer.app` (`com.local-operator.computer`, macOS 14.0+ Swift) + Rust `local-operator-computer` (Windows & Linux Mint/Cinnamon), bundled via `after-pack.mjs` with narrow `build.mac.sign` entitlements and staged to `~/.local/share/lop/computer/` with `cdhash` verification.
2. **Transport & source isolation:** Loopback HTTP/1.1 (`127.0.0.1:0`) with `X-Local-Operator-Computer-Key` + `X-Local-Operator-Computer-Instance`; private `X-Local-Operator-Computer-Control-Key` + `invocation_source: "direct_ui"` required for HUD/voice/restart/wizard-open; `agent_tool` feedback is limited to a nonactivating, click-through cursor for actions and observations.
3. **Policy & guardrails:** Blanket app access once OS permissions are granted, optional user block list (`computer-use-policy.json` v2, fail-closed on corruption/symlinks), non-overridable OS security/password deny-list, Guardrails per-action verification on every action in `batch`, `computer` in `_EXECUTING_TOOLS` credential scan, and V7 voice-never-modifies-policy.
4. **Speed & steerability:** AX-first diffs + safe batching + event-driven `wait_until` + `run_subagent`-backed `ComputerUseWorker` with live trajectory peering and generation-checked mid-flight steering.
