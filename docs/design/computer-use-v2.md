# Local Operator Computer v2 — review, design and revamp

**Status:** proposed · supersedes the conflicting parts of `docs/design/computer-use-and-voice-copilot-rfc.md`
**Date:** 2026-12-24
**Scope:** `local-operator` (Python tool, session integration, voice routes) and `local-operator-ui` (Electron desktop host + native macOS/Rust companion)
**Grounded on:** local-operator `v0.132.10`, companion `0.80.14`

---

## 0. Verdict

Local Operator Computer is not one bug away from working. It is structurally fragile in three independent places, and the fixes are mostly subtraction.

1. **The native engine is slow and brittle.** A full-window Accessibility observation of an ordinary Finder window takes **9.8 s** and returns **2,500 nodes** (the traversal cap); a depth-limited observation of the same window takes 0.24 s and a window screenshot 0.14 s. Per node, the traversal makes two synchronous IPC round-trips; full mode has no wall-clock deadline and no cancellation; a cold Chromium/Electron fallback degrades to ~13 IPCs per node; the settle loop can re-run the full traversal up to 9 times.
2. **The Python control layer gates the agent more than it enables it.** The `computer` tool silently disappears when the companion is not already live; pointer actions require a `frame_id` that only a screenshot observation carries, so the documented `observe(ax) → click` flow cannot work; the fast lane is limited to 6 action kinds, 4 AX roles, and cannot type; the default `cursor_scope="app"` plus the lease state machine turns the second hop of a normal cross-app request into `desktop_busy` or "spoofing"; policy is enforced five times with drifting inputs.
3. **The voice pipeline is a chain of event-driven fail-opens with no clocks.** The most recent live voice attempt ran `start → first_audio → ready → speech → verifying` and then sat in `verifying` for **16.4 s** with no verdict until the user pressed Stop. No code in the local stack has a deadline for `verifying`.

A basic agent path does work when the tree is small (launch app → observe → AX press → type → verify → close, all sub-second per step), so the core mechanics are sound. What fails is the *default* path: big trees, cross-app work, voice, and anything that touches an edge case (a sheet whose `window_id` cannot be re-resolved, a hotkey that failed to register, a Secure Input flag left on by an unrelated app).

The revamp keeps the good bones (native companion as the single control plane, loopback `proto: 1` RPC, AX-first observation with diffs, click-through overlay cursor, zero-idle microphone, permission onboarding) and replaces the layers around them with a much smaller, faster, more permissive design.

---

## 1. What we measured (live, on the current build)

| Probe | Result |
|---|---|
| `POST /status` | 0.01 s |
| `POST /apps` list | 0.04 s |
| `POST /observe` `ax` · Finder window (2,500 nodes, cap hit) | **9.84 s** |
| `POST /observe` `ax` · Finder window, `max_depth=4` (62 nodes) | 0.24 s |
| `POST /observe` `screenshot` · display | 0.15 s |
| `POST /observe` `window_screenshot` · Finder window | 0.14 s |
| `op=observe` `ax` · TextEdit dialog (132 nodes) | 0.28–0.49 s |
| `op=act` `ax_action press` (settle change) | 0.73 s |
| `op=act` `type` | 0.46 s |
| `op=act` `key` | 0.5–1.1 s |
| `op=apps launch` TextEdit (to frontmost) | 2.39 s |

Voice turn (default Computer session, live Voice Lock):

```
10:37:27.505  start       elapsed_ms=479
10:37:27.530  first_audio elapsed_ms=504
10:37:27.942  ready       elapsed_ms=915
10:37:28.797  speech      elapsed_ms=1771
10:37:29.523  verifying   elapsed_ms=2497
10:37:45.186  closed      elapsed_ms=18160   (user pressed Stop; never admitted)
10:37:45.221  stop        elapsed_ms=18195
```

Edge case reproduced while probing: `apps(list)` reported a TextEdit sheet as `window_id=308`; `observe(window_id=308)` returned `window_not_found`. Observing the same app without a `window_id` resolved the sheet's AX subtree immediately.

---

## 2. Findings

### 2.1 Native companion (macOS Swift; the Rust port mirrors the same design)

**BLOCKER**

1. **Full AX traversal is ~2 synchronous IPCs per node, unbounded in time, and uncancellable.** `AccessibilityEngine.traverse` (`AccessibilityEngine.swift:3022-3200`) calls `AXUIElementCopyMultipleAttributeValues` once and `AXUIElementCopyActionNames` once for every node (`:3045`, `:3129` → `:4287`), then walks children. Full observation passes no deadline (`TraversalBudget.fullObservation()`, `:58-64`), so a hung or slow app is bounded only by the 1.0 s per-app messaging timeout × node count, and a client disconnect does not stop it. The Chromium/Electron fallback (`:3104-3121`) re-reads 12 attributes sequentially, i.e. 13–14 IPCs per node. The settle loop (`:1845-1880`) can re-traverse the whole tree up to 9 times.
2. **A 2,500-node tree is returned verbatim by default** (`maxNodeTraversalCap`, `:33`, `:1997`). That is seconds of latency and tens of thousands of tokens for a window a user thinks of as "Finder". `truncated: true` is silent.

**MAJOR**

3. **Lease acquire is gated on the emergency-stop hotkey.** If another app already owns the `⌘.`-style shortcut, Carbon registration fails (`eventHotKeyExistsErr`) and every lease acquire returns 503 `emergency_stop_unavailable` — the agent cannot touch the desktop at all (`AppDelegate.swift:2350-2363`, `HotkeyManager.swift`).
4. **Global Stop revokes unrelated leases.** `LeaseManager.interruptByUser` without a matching lease id revokes *all* active leases, including other sessions' background leases, and permanently marks those ids interrupted (`LeaseManager.swift:575-612`, `AppDelegate.swift:1445`).
5. **Foreground input requires the target to be frontmost and focused, and there is no background input.** `diagnoseInputDestination` returns `not_frontmost_pid` if the user switches apps (`AccessibilityEngine.swift:3556-3596`); `LeaseManager` only allows AX press/set_value/wait on background leases (`:159-162`). "User keeps working while the agent acts" is therefore only supported read-only, and an agent that needs to type must steal focus.
6. **System Settings pane guard is locale-fragile and over-broad.** Sensitive panes are recognised by 25 English title keywords (`PolicyEngine.swift:168-185`, `:596-604`): a non-English Settings window passes the guard, while a Settings window whose title is momentarily unreadable is denied outright.
7. **Global Secure Input blocks the whole desktop.** One focused password field anywhere — or an app that leaves `IsSecureEventInputEnabled()` on — blocks all input, all `set_value`, screenshots and OCR (`PolicyEngine.swift:531-536`, `:420-425`).
8. **Voice hotkey depends on a 2 s host claim plus a ~1 s preroll handshake.** `HostVoiceToggleRouter` asks Electron to claim the press within 2 s (`HostVoiceToggleRouter.swift:21`), the local capture buffers into a bounded preroll (`VoiceCaptureCoordinator.swift:187-191`), and a slow host makes the press fail silently (`AppDelegate.swift:1334-1352`, `:1402-1411`). Three processes are involved in opening a local microphone.
9. **No request timeout or cancellation; concurrent observes pile up.** Every request runs in its own task (`HTTPServer.swift:494-507`) with no server-side processing deadline and no cancellation into the AX traversal.
10. **Closed allowlists for credential apps and "web-capable" apps** (`PolicyEngine.swift:144-157`, `AccessibilityEngine.swift:305-324`) miss apps not on the list while over-blocking ones that are.

**MINOR**

11. `assertEnhancedAccessibility` writes two AX attributes to the target app on every observe (`:3202-3206`), not once per PID.
12. `findRunningApp(windowId:)` scans the whole window list repeatedly per request (`:3373-3391`, `:3406-3424`); `findWindowMetadata` does another scan.
13. `addingMenus` walks the entire menu bar on every desktop-scope observe.
14. `resolveChildren` size-probes the children of every large container (`:3272-3277`).
15. Lease conflict is whole-lease: any non-background (`input`/`stream`) lease conflicts with everything, and two background leases conflict only on the same app (case-insensitive), window or pid; the first conflicting acquire is refused, nothing is preempted (`LeaseManager.swift:18-27, 308`).

### 2.2 Python control layer (`local_operator/computer_use`, ~25.9k lines)

**BLOCKER**

1. **The tool silently disappears when the companion is not already live.** `build_computer_tool` returns `None` unless `run/computer-use/host.json` is advertisable (`tool.py:5726-5743`); reconciliation runs only at turn boundaries (`session.py:28890-28908`); `status()` never auto-launches (`backend.py`). A session without a running companion simply has no `computer` tool — System 2 answers conversationally, no error, no `permission_handoff`.
2. **The fast lane cannot serve either canonical request.** Lane 1 is limited to `REFLEX_SAFE_ACTIONS = {hud_answer, focus_app, open_app, scroll, click_ax, worker_start}` (`dual_process.py:90-99`), `SAFE_AX_ROLES` = 4 roles (`:102-109`), and refuses any text entry (`:450-451`); `parse_app_request` accepts only a bare `^(open|launch|focus|switch to) X$` (`app_intent.py:15-40`). "open Notes and type hello" and "in Slack, reply to Bob" both fall through to the full System-2 turn.
3. **`observe(mode="ax") → click` cannot work unless the AX tree was sparse.** Pointer actions require a `frame_id` present in `observation.frame/frames` (`protocol.py:1164-1203`); an AX-only observation has no frame. `ax_action` is the only escape and cannot handle custom-drawn UI.

**MAJOR**

4. **`cursor_scope` defaults to `"app"`, and the lease-switch rules are byzantine** (`tool.py:1242-1250`, `1290-1316`, `1454-1464`, `1764-1865`). The second hop of a multi-app request gets `desktop_busy` / "Cannot change lease mode" / "target app_id does not match cached observation target … spoofing" (`tool.py:1170-1181`) — the last reads as a terminal security denial.
5. **Batch is a ceremony hazard.** Every action in `batch` goes through guardrails and `ask_approval` (`tool.py:1040-1117`), so a 6-action batch can raise 6 cards; all actions must share one `observation_id` (`:4758-4771`), so after any settle the second half cannot be batched; single `act` skips that path, so the same action behaves differently in `act` and `batch`.
6. **Policy is enforced five times with drifting inputs.** `_op_observe` pre-check omits `window_title`/`is_secure_input` (`tool.py:2979-2983`) while its post-check includes them (`:2869-2928`); `_check_policy_for_action` uses cached values (`:1137-1210`); `evaluate_reflex_safety` (`dual_process.py:407-550`); worker bootstrap (`worker.py:2738-2760`); plus the native engine. A blocked title can pass a pre-check and fail after the RPC.
7. **The reflex lease wrapper adds round-trips and breaks on minimal hosts** (`tool.py:1950-1957`): every reflex action adds `lease_acquire` + `status` + `act`.
8. **Worker machinery is disproportionate and silently degrades.** A worker is a full `run_subagent` session (150-line prompt, observation compaction, JSONL trajectory, generation fences, escalation to a third session with a 300 s timeout; `worker.py:552-645`, `1846-2275`), restricted to `computer` + `send` and capped at 40 steps (`:99-112`, `1611-1710`). `_bootstrap_input_worker` silently returns `[], ()` on any `apps(list)` error (`:2750-2795`).
9. **`system1.py` grounding is neither local nor fast by default.** Three decision-vendor legs (2.5 s each) plus four vision providers, 6 s total budget (`system1.py:1066-1067`, `1332`, `1742`); only on-device OCR is local. `vet_action` is dead code unless the model passes it.
10. **`_ambient_speech` drops plausible utterances** via a canned-phrase/filler list (`desktop_voice.py:950-992`, `1583-1584`).

**MINOR**

11. Observation/frame caches are in-memory, 32/8 entries (`worker.py:1009-1090`); eviction surfaces mid-task as "No valid cached screenshot frame".
12. `DESKTOP_STATUS_CAP_S = 0.25 s` fails closed silently under load (`dual_process.py:131-148`, `1144-1181`).
13. `computer` is classified `exec` tier (`tool.py:425-434`), so `act`/`batch` raise approval cards unless the host runs auto-approval.
14. `REFLEX_MIN_ACTION_CONFIDENCE=0.85` / skip-S2 `0.90` are LLM self-reported magic numbers.
15. Schema gaps a capable computer-use agent needs: clipboard get/set, coordinate action without a prior observation, installed-app inventory, scroll-into-view, a general predicate wait, typing without an `observation_id`, explicit stop/cancel.

### 2.3 Voice pipeline

**Root causes, ranked**

1. **No verdict deadline anywhere.** `desktop_voice.py:1909-1912` is `async for event in client.events()` with no timeout; the Electron host has no `verifying` timeout either (`computer-host.ts:6552-6593`). A silent upstream is an indefinite spinner. Only Stop ends it.
2. **No client-initiated end of utterance.** `session.flush` is only sent in `stop()` (`voice-lock-live-bridge.ts:807`); the hub is the sole endpointer and there is no fallback signal.
3. **Fail-open is event-driven, not time-driven.** Every fallback (`insufficient_audio`, 4503, bridge close) requires the far side to *say something*.
4. **Cold live setup on every press (~0.9 s);** the existing prewarm calls do not warm the STT ticket or TTS (`computer-host.ts:7401-7464`).
5. **Serial paid STT with a second call on short audio** (`desktop_voice.py:1133-1177`).
6. **Spoken replies depend on a 4.8 GB local voice rig with ~11 s warm-up and whole-clip synthesis** (`qwen-rig.ts:108-120`, `352-353`; `qwen-voice.ts:1133-1158`); the cloud TTS cascade exists but is not on the HUD path.
7. **State-machine sprawl:** ~16k lines of UI voice code + ~2.8k `desktop_voice.py` + ~1k `radient_live.py` + ~1k `voice_lock.py`; 16 trace stages; Stage A/B duality with probe TTLs and dark latches; every seam is a silent-drop branch.
8. **Voice Lock is used as an admission gate rather than a speaker filter.** `_on_verified` demands exactly `applied=True, degraded=False, mode=voiceprint, outcome=matched` and closes the socket otherwise (`radient_live.py:970-981`).

**Fragile heuristics that silently drop speech:** ambient wordlist; `insufficient_audio` double-billing; single-RMS squelch (a noisy room never emits a silence gap); `filtered_bystander`; `approval_pending` blocking even "stop"; barge-in pending released only on filtered/refused/admitted (a stalled `verifying` fences the HUD); 4501 latching routing dark for 5 minutes.

### 2.4 What is good and stays

- AX work isolated on a dedicated concurrent queue; batched attribute reads; per-app messaging timeout; probe mode with a real deadline.
- Non-reusable element refs, per-target diff cache with line budget, AXObserver invalidation of the focus epoch.
- Held-input LIFO release on expiry/release/interrupt; lease validation under lock immediately before posting; fail-closed policy file (lstat + O_NOFOLLOW); secure-field redaction; target pinning for background leases.
- Passive listen-only physical-input tap; click-through, non-activating overlays excluded from capture; the user's cursor is mirrored, not moved.
- Zero-idle microphone; VAD pre-roll; barge-in cancel on speech onset; privacy-safe stage logging; the diagnostics doc.
- Concurrent authenticated HTTP server with strict JSON envelopes and a 16 MiB cap.
- Blanket app access + optional user block list; no per-app approval screens.
- The permission onboarding flow (deep links, docked panel, drag-to-Settings, TCC restart survival) — keep as is.

---

## 3. What fast, well-regarded real-time desktop copilots get right

From analysing how the strongest real-time desktop assistants behave (and from general design literature), the pattern is consistent:

- **One warm process, one persistent realtime session.** Audio, video and action messages share a single pre-negotiated low-latency channel; connection setup is pre-warmed so the first frame and first word cost nothing.
- **A deterministic local fast layer** (streaming command parser, focus policy, input pacing, quiet periods, stop handling) around a model — not a second full agent. Latency budgets are explicit (`capture_to_ready_ms`, `speech_to_first_frame_ms`, …).
- **Screen understanding is budgeted**: a small number of encoded frames per second, a line-budgeted AX tree diff, stable element IDs, and notifications that invalidate rather than full re-reads.
- **Focus discipline**: synthesise input for the target app/window without stealing the user's keyboard focus where the OS allows it; track destination app/window; restore focus afterwards.
- **Cooperation with the user**: physical input creates a quiet period and pauses commands; held keys are released; commands can resume after the quiet period. Stop is explicit (Esc twice / a stop shortcut) and scoped.
- **On-screen agency**: a click-through cursor that glides to each action, optional ink/annotations, overlays excluded from capture; optional composited cursor in model frames so the model knows where the pointer is.
- **Task queue with notes**: paused tasks survive crashes; per-window history; one active task at a time in the loop.
- **Onboarding**: deep links into the right Settings pane, a floating panel docked beside it with a draggable app tile, arrow guidance, preflight polling, and survival of the Screen Recording TCC restart.

What not to copy: the volume (a dozen modules, bespoke storage formats, custom shaders), private APIs, hard-coded forbidden-target bundle lists (terminals, browsers, password managers) with hidden overrides, brittle limits (audio-consumption cutoffs, "model fell too far behind the video" disconnects), hijacking the user's Spotlight shortcut, and dependency on a remote account/usage gate.

---

## 4. Local Operator Computer v2

### 4.1 Principles

1. **The native companion is the control plane.** One process owns AX, capture, input, leases, policy, HUD, mic. Python is a thin client; Electron is a view.
2. **The agent's default path must always work.** The `computer` tool is always advertised when the platform is supported; first use starts the companion if it is not running. Nothing is silently absent.
3. **Boundaries, not blocklists.** Enforce real OS boundaries (Secure Input for typing, OS consent/security surfaces, the companion's own controls, the user's optional block list). Delete keyword, locale, role, action and app-name allowlists. If the user asked for it and the OS allows it, the agent may do it.
4. **Observation is cheap by default.** Visible-first, depth- and node-bounded, deadline-bounded, cancellable, cached per (target, epoch), and diffed via notifications.
5. **Leases express ownership, not permission.** Background (per-window/per-app) leases coexist across distinct apps and windows; any device (`input`/`stream`) or desktop lease conflicts with everything, and vice versa. A conflicting acquire is refused with a retryable 409 `desktop_busy` carrying `expires_in_s` (the holder's remaining TTL, ≤ 300 s) — no preemption or queue; waiting/retrying after release or expiry is the path. Leases expire and never gate on unrelated subsystem health.
6. **Cooperation beats exclusivity.** Do not steal focus to act; when the human uses the machine, pause (not kill) and resume.
7. **Two loops, one brain.** A light reflex loop answers in well under a second or hands off; a full background session does the thinking and tool work; both use the same `computer` tool and the same policy, and they communicate in both directions while running in parallel.
8. **Every stage has a clock.** Nothing waits indefinitely on another process.
9. **Decisions come from models, not keyword lists.** Classification, routing, vetting and judging are done by the fast tier (a forked call on the cached stable prefix) or by the large tier. No regex, wordlist, locale-specific window title or app-name allowlist decides behaviour: OS configurations, languages and phrasings are unbounded.
10. **Provider-agnostic and failover-first.** Every model call in both loops resolves through the user's provider, their chosen model and their failover cascade — including cross-provider failover when quota or auth runs out. Model tiers are derived from provider model metadata, not from a release-time table.
11. **The user's pointer is context.** The agent always knows where the user's cursor is, what is under it, and where it has been in the last few seconds — so "this", "that one" and "I'm circling it" resolve to the thing the user is pointing at.

### 4.2 Components

```
 user (⌥Space / text)
        │
   ┌────▼─────────────────────┐   events (voice, pill, HUD, cursor)
   │ Native companion (Swift) │◀──────────────────────────────┐
   │  AX · capture · input    │                               │
   │  leases · policy · HUD   │                               │
   │  mic+VAD · permissions   │                               │
   └────┬─────────────────────┘                               │
        │ loopback HTTP `proto: 1` (127.0.0.1:0, host.json)    │
   ┌────▼─────────────────────┐         ┌──────────────────────┴─────┐
   │ Python harness           │◀────────│ Electron desktop host      │
   │  `computer` tool         │         │  pill/card, shortcut,      │
   │  ComputerSession (brain) │         │  settings, permission UI   │
   │  reflex loop (System 1)  │         └────────────────────────────┘
   │  voice ingress (STT/TTS) │
   └──────────────────────────┘
```

- The **native companion** keeps its loopback server, discovery record and auth headers (`host.json`, `X-Local-Operator-Computer-Key/Instance`). The private control key remains for direct-UI operations (HUD show/hide, stop).
- **Python** exposes one op-based `computer` tool and owns the session/agent logic.
- **Electron** owns windows, settings, shortcut configuration, and the permission flow UI. It must not sit in the hot path of a voice turn.

### 4.3 Two loops, one brain

**Reflex loop (System 1).** A small, fast model loop over the same `computer` tool, bounded to ≤ 2 tool calls and ~1.5 s:
- input: transcript, frontmost app + a compact screen context (one window screenshot + visible-first AX summary), and a short summary of the active Computer session;
- output: `say` (immediate answer, spoken and shown), `actions` (real `computer` calls executed immediately, any action kind), or `handoff` (text + plan hint);
- `handoff` enqueues the utterance on the **background ComputerSession** (the brain: a normal full `lop` session with every tool) and returns control to the UI;
- the background session streams step summaries to the pill and may call `hud` to speak a final answer (`speak` op), which the voice layer renders with streaming TTS.

There is no separate allowlist, confidence gate, ledger, dedup wrapper or short-circuit race. Safety is the same policy boundary every tool call goes through.

**Bidirectional, parallel loops.** The two loops share one per-conversation turn bus and run at the same time:
- The reflex loop publishes `observation` and `result` events (what is on screen, what it executed, new user speech) that the background session reads as steering context.
- The background session publishes `directive` events (the next concrete on-screen step, "wait for the dialog then fill it", "ask the user") that the reflex loop turns into immediate tool calls.
- A directive from the brain takes precedence over the reflex model's own choice; a generation number makes superseded directives inert. An action ledger prevents the two loops from repeating the same click.

**Keeping the fast loop warm:** the reflex model call, screen context cache and TTS connection are pre-warmed on pill summon; the screen context is refreshed on a short TTL and invalidated by AX notifications. The reflex system prompt is a fixed, cacheable block placed first so the provider's prompt cache serves the fork cheaply.

### 4.4 Leases and concurrency

Two lease kinds, both held by a stable owner id (session id + worker id):

| | `desktop` | `app` |
|---|---|---|
| Scope | whole device: system pointer, keyboard focus, app switching, display screenshots | one app, or one app window |
| Exclusivity | **at most one holder machine-wide** | many in parallel on distinct targets |
| Grants | everything an `app` lease grants, plus cross-app actions and global input | observe (AX/screenshot), AX actions, window-scope input where the OS permits (`CGEventPostToPid`, AX set-value), window management |
| Conflicts | any held lease conflicts → acquire refused 409 `desktop_busy` (retryable:true, `details.expires_in_s` = holder's remaining TTL, ≤ 300 s) | same app (case-insensitive), same pinned window or same pid held by another → same `desktop_busy` refusal; distinct apps/windows coexist |
| Preemption | none — no preemption or queue: wait for release/expiry and retry (only a user interrupt revokes a lease) | — |
| Expiry | TTL + heartbeat; released on turn end / idle / explicit release | same |

Rules:
- **Observation never needs a lease.** Any session may read status/apps; AX/screenshot observation is gated only by policy.
- **Acting auto-acquires** `app` (single target, non-focus-stealing) or `desktop` (cross-app / pointer / typing into a foreign focused app). An agent may also acquire explicitly (e.g. "hold onto this window while I think").
- **User input pauses, never kills.** Physical mouse/keyboard activity pauses automation for a short quiet window and resumes; held keys/buttons are released. Only an explicit stop cancels.
- **Stop is scoped.** A session's stop interrupts its own leases/workers. The global stop hotkey pauses everything; it does not poison other sessions' lease ids.
- **Lease acquisition never depends on unrelated subsystem health** (emergency-stop hotkey registration is best-effort; if registration fails, fall back to a global event tap / HUD stop).
- **Edge cases to handle explicitly:** target closes/app quits → `target_gone` + auto-release; sheets and dialogs resolve through the app when a `window_id` does not (this is the `window_not_found` repro); multiple windows of an app; multi-display; off-space/minimized windows; holder process death → lease expiry via heartbeat/process watch; app-level lease vs window-level lease overlap; re-entrancy (same owner re-acquiring is idempotent).

### 4.5 Speed budgets (targets)

| Stage | Target | Now |
|---|---|---|
| Hotkey → pill visible | < 50 ms | ok |
| Hotkey → mic open | < 100 ms | up to ~1 s+ (host claim) |
| Speech end → transcript | < 300 ms | unbounded on hub verdict |
| Transcript → first feedback (ack / answer / action) | < 300 ms | ~1.5 s + LLM |
| AX observe (default window, visible-first) | < 300 ms | 0.24 s @depth 4; 9.8 s full |
| Screenshot (window) | < 200 ms | 0.14 s |
| Click / type | < 100 ms + settle | 0.46–1.1 s incl. settle |
| Stream keepalive / STT ticket | pre-warmed | cold ~0.9 s per press |

### 4.6 Policy and safety boundaries (what's left)

Enforced once, in the native engine, mirrored read-only in Python for tool-level errors:

- **OS consent and security surfaces** (system password/consent agents, TCC prompts) — refused.
- **Secure Input / secure text fields** — typing refused while a secure field is focused; secure values redacted. Scoped to the focused field: one password field elsewhere must not block observation, screenshots or other apps.
- **The companion's own controls** — refused (no self-driving).
- **User block list** (`computer-use-policy.json`) — optional, honored, fail-closed on corruption/symlinks.
- **Voice never modifies policy or grants permissions** (V7).
- **Unsafe / uncertain actions are not auto-approved by a model's own claim**; approval, where required, comes from the operator UI.

Removed: hard-coded credential-app prefix lists; English title keyword matching for Settings panes (replace with pane identifiers/URLs if a guard is kept at all); "no title → deny"; the closed web-capable app list; `REFLEX_SAFE_ACTIONS`, `SAFE_AX_ROLES`, text-entry refusal in the fast lane, `parse_app_request` fullmatch regex, `_ambient_speech` wordlist, `_COMPLEX_OR_HISTORY_CUE_RE`; the per-action approval duplication in `batch`.

### 4.7 Tool surface v2

One deferred `computer` tool, always present:

- `status` — host, permissions, displays, leases, listening, `user_pointer` (position in display points, display id, element under the pointer).
- `apps` — `list | focus | launch | move | resize | minimize | zoom | close`; list includes installed apps (optional).
- `observe` — `ax | ax_diff | window_screenshot | screenshot | ocr | stream_frames`; params `app_id`, `window_id` (optional), `max_depth`, `max_nodes`, `include_ocr`, `format/scale/max_edge`, `display_id`, `crop`, `pointer_history_s`. AX results are visible-first, bounded, and carry `truncated` + an expand cursor.
- `act` — one action; **target optional**; coordinates in display space or frame space; `ax_action` by ref; `type`/`key` need no observation; actions: `click, double_click, triple_click, hover, mouse_down, mouse_up, drag, scroll, type, key, paste_text, ax_action (press/set_value/focus/show_menu/raise), wait, wait_until, scroll_into_view, clipboard_get/set`.
- `batch` — ordered actions on one target (or with explicit targets), one policy check and one approval decision for the batch as a whole; stops at the first failure with a truthful partial receipt.
- `lease` — `acquire | release | update` (`mode: desktop | app`), owner inherited.
- `worker` — optional: a background subagent with the **full toolset** (`worker_start/status/steer/stop`), not a restricted child.
- `hud` — show/update the on-screen card (step label, answer text, `speak`).
- `permissions_guide` — read-only status + onboarding.
- `record_start/stop/status` — recording is a CLI/UI feature and should be out of the default agent schema unless requested.

`cursor_intent` (the short public label on the cursor) stays. Observation caching becomes an implementation detail (LRU keyed by target + epoch), not something the model must manage: passing a stale `observation_id` is an ordinary error that the tool auto-recovers from by re-observing, not a policy violation.

### 4.8 Voice pipeline v2

```
⌥Space → companion opens mic immediately (local VAD, pre-roll)
        └─ PCM stream → Python voice ingress (WebSocket on the local server)
                       ├─ streaming STT (interim text to the pill)
                       ├─ Voice Lock verification in parallel, ≤ 500 ms; on
                       │  timeout/error admit as "unverified" and re-verify async
                       └─ on local end-of-utterance (+ explicit flush):
                          final transcript → reflex loop / ComputerSession
```

- **One path.** No Stage A/B duality, no slot authority, no probe TTL, no dark latch. The companion talks to the Python server directly; Electron only renders.
- **Explicit end of utterance.** Local endpointing plus a client `flush`; the far side is no longer the only endpointer.
- **Every stage has a deadline** (verify 500 ms, STT 8 s, reflex 1.5 s, turn watchdog). On timeout the pill shows a retry/“didn’t catch that” and returns to listening.
- **Streaming TTS** from the existing cloud cascade with a warm connection and a phrase cache for common acknowledgements; the local voice rig is optional, never required.
- **Barge-in**: new speech cuts playback at onset (already works); a stalled `verifying` can never fence the HUD.
- Remove the ambient wordlist, the strict voiceprint gate, and the `approval_pending` block of "stop".

### 4.9 Observation engine v2 (native)

- **Traversal:** one batched attribute read per node (role, subrole, title, description, value, enabled, focused, position, size, children). Action names are fetched **lazily** on `ax_action` (or only for interactive roles when requested) — no second IPC per node.
- **Batch failure:** split into a core batch (role, value, enabled, focused, position, size, children) and an optional batch (subrole, description, identifier, placeholder) instead of 12 sequential reads; never more than 2 IPCs per node.
- **Budgets:** wall-clock deadline per request (default 2.5 s, max 8 s), `Task.isCancelled` and client-disconnect checks each node, default `max_nodes` ~600 (visible-first, prune off-screen rows), `max_depth` default 12; return `truncated` + node count.
- **Settle loop:** total deadline (e.g. 600 ms across retries), never 9 full re-traversals.
- **Fixed overhead:** one window-list scan cached per request; `assertEnhancedAccessibility` once per PID; observer install once; coalesce concurrent observes of the same target (single-flight, followers share the result).
- **Sheets/dialogs:** resolve a sheet's `window_id` through the owning window's AX tree (fixes the `window_not_found` repro); `apps list` should not return ids that `observe` cannot resolve.
- **Diffs:** keep the existing line-budgeted diff + notification invalidation; push a `tree_changed` event so long polls do not re-read.

### 4.10 Input, focus, cooperation v2 (native)

- Prefer `CGEventPostToPid` and AX actions for app-leased targets so an agent can type/click in its own window **without taking the user's focus**; use global `CGEventPost` only under a `desktop` lease.
- Under an `app` lease the system pointer is not moved; under `desktop` the visible cursor overlay glides to each action (existing overlay).
- When the target is not frontmost and the OS requires focus for a particular action, surface a single clear `needs_focus` result (with `apps focus` as remediation) rather than a generic `not_frontmost_pid`.
- Physical input → quiet period (default 800 ms) → resume; held inputs released; explicit stop only.
- Focus restoration: remember the pre-task frontmost app and restore it when a `desktop` lease is released without a new target.

### 4.11 Permissions and onboarding

Keep the existing flow (deep links, docked panel with draggable app tile and arrow, 250 ms read-only preflight polling, `--after-tcc-restart`). Reduce `lop computer`/settings surface to: status, open wizard, block list.

### 4.12 Model routing for the two loops (provider-agnostic, failover)

The existing `providers/model_tiers.py` already resolves `mini` / `mid` / `large` tiers per session and `model/discovery.py` folds each provider's live model list into the registry. v2 builds on both instead of the hard-coded rosters being the source of truth.

**Tiers.**
- `large` — the background session's model: the user's configured session model (or, for a provider that offers it, an "auto" route respecting the user's cheap-vs-capable preference).
- `mid` — optional planner/worker tier.
- `fast` — the reflex loop (transcript → answer/action/handoff), response vetting, classification and judging on the stable prefix. This tier must support vision + tool calling + low TTFT.

**Tier derivation from provider metadata (no release-time table of truth).**
- Primary truth is the provider's own model listing, which the registry already ingests: context window, capabilities (vision/audio/tools), reasoning-effort ladder, price, and any explicit tier/speed fields the provider publishes.
- When a provider exposes no explicit tier, derive one **provider-relatively**: rank that provider's chat-capable models by price and any published speed data; classify model *families* by the provider's own naming convention (fast families vs large families), which is model metadata, not a keyword about the user's environment.
- Any model the heuristics cannot place is labelled once per catalogue version by a small fork of the large-tier model on the cached prefix (`fast | mid | large`) and cached until the listing changes. A newly released model is therefore usable on the next catalogue refresh without a code release.
- User selections always win: a chosen session model is `large`; the user's effort/cheap-vs-capable setting narrows the `fast` candidate order (e.g. a Radient `auto` route is used as-is for `fast`, with the cheap/capable knob applied); local single-tier providers (ollama/lmstudio/vllm/llamacpp) never call out — the reflex loop uses the same local model or degrades to a deterministic HUD ack.

**Failover for both loops.**
- Both loops resolve through the same cascade the session already uses: accounts within a provider first, then providers in the user's configured fallback order, then any other provider with stored credentials. Example: default Anthropic — the background loop uses Anthropic's large model and the reflex loop Anthropic's fast model; if Anthropic is exhausted, both fail over to OpenAI (large → its large model, fast → its fast model), and so on.
- A failed candidate is benched briefly (existing cooldown) and the next candidate in the ordered list is tried with the same request; a tier call never fails because one provider's model is gone.
- The reflex loop's candidate list is `mini` + `mini_fallbacks` built from that same order (primary provider → the user's fallback chain → providers with credentials), not a fixed provider list.
- Failover is observable: HUD/status shows which provider/model served each loop, and the session keeps the standard failover receipts.

### 4.13 Benchmark and end-to-end test harness

A local, scriptable harness that proves the vision end to end and guards regressions:

- **Driver:** a benchmark runner (extending the existing `scripts/bench_computer_core.py` / UI `bench-computer-slo.mjs` and the native action benchmark runner) that boots an isolated config root + companion, runs a scenario, and emits a JSON receipt of pass/fail, step count, and timings.
- **Scenarios (deterministic fixtures first):** open app + type; cross-app (two apps, cross-app lease); locate-and-click (AX and screenshot/OCR paths); screen question answered by the reflex loop; a multi-step task handed to the background session; voice-turn playback through the real pipeline; lease contention (two sessions hold parallel background app leases; a conflicting desktop or same-app claim is refused 409 `desktop_busy` with `expires_in_s` until they are released); human-interference (simulated physical input pauses and resumes); edge cases (sheet window, covered window, hung app, missing permission); provider failover (simulate 429/quota on the primary and assert the other provider serves both loops).
- **Metrics:** hotkey→mic, speech-end→transcript, transcript→first feedback, AX observe latency, action latency, task success, total model calls and cost per tier.
- **Tiers:** a fast smoke set in CI (fake companion / recorded fixtures) and the real-machine suite run for release QA; results stored as receipts so a change is judged on numbers, not claims.
- **Pointer scenarios:** current pointer + element under it resolve correctly on a known control; a scripted circling motion over one of two similar controls followed by "switch this one" resolves to the circled control; trail ring buffer unit tests (10 s window, hard point cap, down-sampling, synthetic agent points excluded, cleared on stop/hide).

### 4.14 User pointer: current position and a bounded passive trail

The user points at things with the mouse while talking ("switch this and switch this", "I'm circling the one I mean"). Computer use must see that.

- **Current pointer.** Every `status` / `observe` result and the reflex loop's context snapshot carries `user_pointer`: screen position in display points, display id, and the element under the pointer (owning app/window, AX role/name/ref via hit-test at that point). Captured at snapshot time, never inferred.
- **Passive trail (ring buffer).** The companion records the user's physical pointer from the existing passive input tap: samples `(x, y, t)` plus click markers and dwell anchors. A fixed-capacity ring buffer holds the **last 10 s** by default (configurable 5–30 s), bounded by both time and a hard point cap (e.g. 600 points). Sampling is event-driven and down-sampled (append a point only when it moved ≥ 2 pt or ≥ 40 ms elapsed), so idle cost is zero and memory is tens of KB. It runs only while Computer is active (pill open / listening / a computer session holds a lease or the reflex loop is engaged), lives in memory only, is never persisted, and is cleared on stop/hide. Synthetic agent events are excluded (the input engine already tags them).
- **Trail in the loop context.** The reflex snapshot includes the recent window of the trail since the last utterance (clipped to the buffer): bounding box, ordered waypoints, dwell anchors, click points — and, when the window is non-trivial, a screenshot cropped to the trail's bounding box (existing capture path) so the model sees what the gesture encircled. The model interprets the shape (loop, line, dwell, click); no gesture heuristics or keyword lists.
- **On demand.** `observe` accepts `pointer_history_s` (≤ the buffer span) and returns the trail plus the bounding-box crop for the background session after a handoff.
- Multi-display: positions are display-scoped display points, consistent with action coordinates.

---

## 5. Delivery plan

### Phase 1 — Unblock end-to-end (1–2 PRs per repo)
1. Native: AX hot path (single IPC per node, lazy actions, split fallback, deadline + cancellation + single-flight, lower default cap, once-per-PID enhanced AX, cached window scans, settle deadline, sheet window resolution).
2. Native: leases — emergency-stop registration best-effort; scoped interrupt; background (per-app/window) leases in parallel across distinct apps/windows; a conflicting device/desktop acquire is refused with retryable 409 `desktop_busy` + `expires_in_s` (no preemption; wait for release/expiry); `needs_focus` remediation.
3. Native: policy trim — pane guard via identifiers (or dropped), Secure Input scoped, credential/web allowlists removed.
4. Native: voice hotkey opens local capture immediately (host claim no longer on the critical path).
5. Python: `computer` tool always advertised + auto-start companion; `act` without `observation_id` / with display coords; remove reflex allowlists and `parse_app_request`; default `cursor_scope="desktop"` with seamless lease switching; single policy check; remove `_ambient_speech`; add clipboard, `scroll_into_view`, `wait_for`.
6. Voice: bounded `verifying` (and every stage), client `flush`, streaming TTS on the HUD path, remove the wordlist and strict voiceprint gate.
7. Pointer context: `user_pointer` (position, display, element under pointer) in `status`/`observe`/reflex snapshot; bounded 10 s passive pointer-trail ring buffer (event-driven down-sampled, hard point cap, memory-only, cleared on stop); `pointer_history_s` on `observe`; end-to-end deictic-pointer benchmark scenario.

**Acceptance:** a fresh session with only the shortcut enabled completes, on a real machine: "open TextEdit and type hello" (voice and text), "what's on my screen?" (reflex answer), "in Slack, reply to Bob 'on my way'" (cross-app), and a Finder AX observe in < 500 ms; a voice turn always gives a visible outcome within 1.5 s (answer, action, handoff, or retry) — never a spinner.

### Phase 2 — The two-loop redesign
- Replace `dual_process.py` + the `ComputerSession` orchestration with the reflex loop (tool-capable, no allowlists) + background session handoff + streaming TTS, with the bidirectional turn bus.
- Tier routing v2: `fast` tier derived from provider model metadata (live listing + provider-relative ranking + one cached classification fork), both loops over the user's failover cascade; remove the hard-coded roster as the source of truth.
- Replace every keyword-based decision (routing cues, app-intent regex, ambient speech wordlist, Settings title matching) with a fast-tier fork on the cached prefix or the large tier.
- Simplify `worker` to a normal background subagent with the full toolset.
- Shrink `system1.py` to OCR + one vision call; delete the three-vendor cascade and route bench.
- Build the benchmark harness (§4.13) and record baseline receipts.

### Phase 3 — Subtraction and release
- Delete dead paths; target ~10–12k Python lines (from 25.9k) with more capability; trim the native policy/lease/voice code.
- Independent review, real-path QA (small tree, big tree, Electron app, sheet, cross-app, user interference, locked screen), benchmark receipts, release.

### Known open questions
- Whether non-focus input via `CGEventPostToPid` is reliable enough across AppKit/SwiftUI/Electron apps for typing under an `app` lease, or whether `app` leases should stay AX-only for input and surface `needs_focus` for keyboard.
- Whether to keep the sensitive System-Settings pane guard at all (identifier-based) or leave it to the OS authentication prompts and the user block list.
- Rust (Windows/Linux) parity timing for Phase 1 native items.

---

## Delivery record — 2026-12-25

Every slice below is merged on `main` (v0.132.19+) and present in the working tree of
`~/local-operator`; the code can be run end-to-end from this checkout.

| Slice | PR | Merge commit | What landed (paths) |
| --- | --- | --- | --- |
| Pointer context | #5817 | `80a893f889` | `computer_use/pointer_context.py`; `protocol.py` (`UserPointer`, `PointerTrail`, `pointer_history_s` bounded 0–30 s); `backend.py` `user_pointer` capability gate; `tool.py` observe trail; reflex snapshot |
| Voice v2 | #5819 | `c6a3ed7135` | bounded `verifying` + stage deadlines in `desktop_voice.py`; `_ambient_speech` wordlist and stop-gate removed; `tests/unit/voice/` |
| Tier routing + failover | #5820 | `a5da8ecb6d` | `local_operator/providers/model_fast_tier.py`, `model_tiers.py`; failover cascade for both loops |
| Two-loop turn bus | #5822 | `c8da7017dc` | `computer_use/turn_bus.py`; `dual_process.py` reflex handoff / directive lane; HUD steering |
| Benchmark harness §4.13 | #5825 | `0c7a615302` | `computer_use/bench_scenarios.py` (16 scenarios); `scripts/bench_computer_v2.py`; `tests/unit/computer_use/test_bench_v2.py` |
| Policy heuristic removal | #5829 | `7b4231023e` | `computer_use/policy.py` + callers: name/title allow–deny heuristics removed; companion self-protection, Secure Input and the user block list stay |
| Worker / system1 simplification | #5832 | `eb3a3f301c` | worker is a full-toolset background subagent; `system1.py` single vision call |
| Voice utterance STT deadline | #5836 | `635dfdfa96` | `server/routes/desktop_voice.py`: one shared `_UTTERANCE_DEADLINE_S = 8.0`; overruns return 504 `stt_timeout` ("I didn't catch that.") |
| Anonymized wording | #5838 | `266ece012c` | third-party product name removed from computer-use copy and tests; parity tests renamed to `tests/unit/computer_use/test_computer_parity.py` |

### Benchmark receipt — run 2026-12-25

- `benchmarks/computer_use_v2/bench-receipt-2026-12-25.json` and `.md`
  (schema `computer_v2_bench/1`, driver fake companion + real-router voice rig,
  16 scenarios, **16 passed / 0 failed / 0 skipped**; see
  `benchmarks/computer_use_v2/README.md`).
- Scenarios: `open_app_and_type`, `cross_app_sequence`, `locate_and_click`,
  `screen_question_reflex`, `background_handoff`, `voice_turn_ingress`,
  `lease_contention`, `human_interference`, `edge_sheet_window`,
  `edge_covered_window`, `edge_hung_app`, `edge_missing_permission`,
  `provider_failover`, `pointer_resolves_element`,
  `pointer_trail_in_reflex_context`, `pointer_history_on_demand`.
- Reproduce: `PYTHONPATH=. python scripts/bench_computer_v2.py --json-out <file> --md-out <file>`.
  Unit coverage: `tests/unit/computer_use/` (bench, pointer, turn bus, failover,
  voice, policy, parity).

### Acceptance

- Automated: bench harness 16/16 passed (receipt above) — fake companion and
  fake model drivers (deterministic fixtures), not a live-desktop run. The
  harness is `scripts/bench_computer_v2.py` over
  `local_operator/computer_use/bench_scenarios.py`; unit coverage
  `tests/unit/computer_use/test_bench_v2.py`.
- Live machine, lop 0.132.35 (2026-12-25 09:49–09:52): an Option+Space session
  admitted the voice turn and launched Chrome via the computer tool, but
  exposed three defects still being fixed:
  1. the live-voice watchdog fired at 1.5 s (reason `turn_timeout`) while the
     fallback transcription was still running, returned the pill to listening,
     and the late transcript was then admitted anyway (11 s after speech);
  2. the first turn's model reply completed at 09:50:01.5 but was only
     persisted at 09:51:16.6 — a 75 s stall, during which the next utterance's
     `card.status.steering` ("Updating…") showed on the card;
  3. that next turn used the `browser` tool (amazon.ca) instead of the
     `computer` tool, although it came through the Option+Space HUD.
- Live acceptance is not yet confirmed; the three defects above are tracked as
  in-flight fixes in separate branches.
