# Subagent composer — messaging a child from every surface

Status: design (architect pass, 2026-11-30). Worktrees verified: core
`c83ff8ae8567`, desktop `83341789f6e`, mobile `e575a759`. Every `file:line` below
was re-read on those heads.

Operator request (verbatim): *"Can you make it so that across the surfaces (TUI,
UI, mobile relay, mobile app), we can message subagents and not just parent
agents? Make sure it supports everything and has the same composer style (STT,
model change, effort change, attachments, paste attachments, send/steer/queue,
etc."* Follow-up: *"Follow how it works on the antigravity app where it just
shows an equal size composer, same details, etc. just in the separate trajectory
but split in the view. We already have this but we just don't show the composer
in the UI or support that send/steering/wake, etc."*

## 1. The problem as found

A child is a real in-process `Session` (`harness/subagent.py:4585
_build_child_session`) that runs exactly ONE `prompt()` — its task
(`subagent.py:3062-3073`) — and settles when that turn returns
(`comms.detach`, `harness/comms.py:1622-1632`: `record.child = None`,
`settled = True`). While live it already accepts everything the parent's composer
sends: `Session.steer(text, images, audio, documents, input_mode, input_path,
message_id, delivery, …)` (`session/session.py:12188-12206`),
`steer_message(message, delivery)` (`:12342`), `recall_steering` (`:12611`),
`set_model(spec, effort_choice=)` (`:8969`).

The ONLY route into a child is `SubagentComms` (`comms.py:1313`), through the
three-method `ChildSession` protocol (`comms.py:489-504`:
`queue_aside`/`steer_message`/`subscribe`), and its only caller is the model's
`hub` tool (`tools/builtin.py:38588-38601`, `:38471` set_model, `:38496` resume).
Consequences for an operator surface:

- Text-only. `comms.send/steer(job_id, text)` (`comms.py:3130`, `:3136`) build a
  `<parent-message>` envelope (`_format_to_child`, `:4332-4339`) and no attachment
  reaches the child.
- Actor-blind. `_journal_communication` (`:4378-4412`) records
  `direction/kind/body` but no actor; a child's transcript cannot say "the
  operator said this" vs "the parent said this".
- Model policy is the model's. `comms.set_model` refuses a specific model unless
  `subagents.model_choice=model` (`:2660-2690`, `model_may_choose_tier`,
  `subagent.py:1006`), a gate that by its own docstring governs the *delegating
  model*, not a human.
- The wire is root-scoped. Of every `ControlOp` (`mobile/types.py:570-680`) only
  `job_cancel {job_id}` (`server.py:10268`) and the payload op `job_trajectory`
  (`server.py:10709`, `_PAYLOAD_OPS` `:1192`) address a job. `job_cancel`
  deliberately skips stop attribution for task rows and names this feature as the
  condition to fix it (`serving.py:12894-12908`).
- Surfaces are read-only by construction: TUI `_open_subagent_view`
  (`tui/app.py:40506`) → `_set_composer_read_only(True)` (`:43897`),
  `READ_ONLY_NOTE` (`tui/widgets/subagent_view.py:208`); desktop
  `ReadOnlyFooter` (`run-child-reader.tsx:471`, mounted `:1209`) and
  `docs/run-sidebar.md §5.6` forbids steering; mobile `[jobId].tsx` is a one-shot
  `loadAgent`/`loadAgentHistory` page (`:91-102`) with no composer.

Correction to the brief: the desktop right slot is NOT capped at 640 px. The
ceiling is `RIGHT_SLOT_MAX_PX = 1200` (`chat-sidebar-layout.ts:149`), bounded by
the row minus `CHAT_PANE_MIN_PX = 480` (`:71`); `RUN_PANEL_MIN_PX = 320`
(`ui-preferences-store.ts:2101`, resolver `:1798`). An equal split is reachable
today by drag; what is missing is a *preset*, not a cap raise.

Also verified: the TUI has no STT (the only "dictation" in `tui/app.py` is
tool-call dictation, `:16180`, `:63659`). The mobile relay's `/api/transcribe`
(`mobile/daemon.py:13706`) is session-agnostic and already serves a child composer.

## 2. Options

| | Option | Verdict |
|---|---|---|
| A | Extend the `hub` tool and have surfaces call it | Rejected: `hub` is a model tool with model-policy gates and `<parent-message>` framing; surfaces would impersonate the parent. |
| B | Make each surface talk to the child `Session` directly (child HTTP/socket server) | Rejected: the child has no socket; the parent runtime owns it, the job table and the alias map (`comms._aliases`, `:1326`). Three new transports for one object. |
| C | **One job-addressed family of control ops on the parent runtime, implemented once in `SubagentComms`, exposed through the existing `_dispatch`, `AttachClient`, desktop routes and the relay's `/command` passthrough** | **Recommended.** Every surface already speaks this wire (desktop `bridge.remote.admit_prompt`, `desktop_sessions.py:5086`; relay forwards any shape-valid op, `daemon.py:10515`, `:10765`; attached TUI = `AttachedSession` → `AttachClient`). Smallest change that reaches all four surfaces. |

## 3. Core contract (single source of truth)

### 3.1 Child states and what a composer press means

A live child is *always mid-turn*: there is no "idle between turns" (§1). So the
parent composer's send/steer/queue vocabulary maps without a new verb:

| Child state (`SubagentNode.status`/`live`, `comms.py:462-486`) | Send (Enter) | Steer / Queue chord (`delivery`) | Stop | Model/effort |
|---|---|---|---|---|
| `pending` (record, `child is None`, job running — capacity gate) | buffered on `record.pending` as today (`comms.py:3150-3157`) → `outcome: queued` | same | `pause` | applied at launch via `record` pin → `queued` |
| `running` (`record.child` live) | `child.steer_message(msg, delivery=<busy default>)` → `injected` | `steer_message(msg, delivery=steer\|queue\|both)` — exactly `Session.steer_message`'s busy-delivery semantics | `comms.pause(by=operator)` → `paused` | `comms.set_model(..., by="operator")` → in-force at next model call |
| `paused` / settled (`completed`, `failed`, `cancelled`) | `comms.resume_async(job_id, text, model=None)` → **new job id**, `outcome: resumed`, `job_id: <new>` | treated as Send (nothing to steer) | no-op `409 child_not_live` | `set_model` → `409 child_not_live` (pick on the resume instead: `model` field on `child_input`) |
| unknown / another session's child | `404 unknown_job` | same | same | same |

"Wake" = resume with the typed text as the follow-up instruction. It is
*explicit*: the client sends `resume: true` when its snapshot shows the child
settled/paused; without it a settled target answers `409 child_not_live
(resumable: true)` so a race (child settled between paint and press) never spends
a relaunch the user did not see coming. The composer paints "Sending will resume
this subagent" in that state (§4–6).

Operator input is a **real user message**, never an aside: `queue_aside`
(`comms._deliver`, `:4188-4198`) stays the hub's note channel.

### 3.2 Envelope, journal, parent notice

- Model-facing text: `<operator-message>\n{instruction}\n\n{text}\n</operator-message>`
  with `OPERATOR_MESSAGE_TAG` beside `PARENT_MESSAGE_TAG` (`comms.py:130-131`) and
  ONE instruction (`"The operator — the human this session ultimately serves —
  is speaking to you directly, not your parent agent. Apply it from now on."`).
  Distinct from `<parent-message>`: a bare user row would read as the parent's
  words, since the child's launch prompt is itself a user-role row. Add one
  sentence to the child system prompt (where `<parent-message>` is introduced).
- Row marker: reuse `provider_payload["hub_receipt"]` (`comms.py:3185-3195`,
  `harness/hub_receipts.py:27`) with `actor: "operator"`, `surface:
  tui|desktop|mobile|remote`, `steer: true`, `body`. Surfaces already render the
  fact instead of the XML from this marker (`subagent_view.py:741`), so they
  need only a label: "You" / "Operator (phone)".
- Journal: `_journal_communication(..., actor="operator", surface=…)`; details
  gain `actor` (default `"parent"`, additive) and `surface`.
- Parent notice: after `injected|queued|resumed`, `comms` queues ONE aside on the
  parent — `queue_aside_coalesced` (`session.py:30583`) keyed `operator-child-input:<job_id>`
  — `"<notice>The operator messaged your subagent <label> (<job_id>) directly:
  "<first 200 chars>"</notice>"`. Not a steer; the parent's turn is not touched.

### 3.3 Control ops (runtime `_dispatch`, `server.py:9434`; shape in `validate_control_frame`, `types.py:252`)

All additive — no `PROTOCOL_VERSION` bump, same precedent as `job_cancel`
(`types.py:671-679`). An old runtime answers `error: unknown op`, which every
client renders as "this session's runtime predates subagent messaging" (same
sentence family as queued asks, `types.py:610-616`).

```
child_input      {job_id, command_id, text, images?≤8, files?≤8 (FileRef digest), audio?≤1,
                  delivery?: steer|queue|both, input_mode?, input_path?, resume?: bool,
                  model?: "provider/model_id"|"inherit" (resume only), inline_ui?: bool}
  → ack {detail, job_id (canonical AFTER the call), outcome: injected|queued|resumed,
         resumed_from?}
child_set_model  {job_id, provider?, model_id?, effort?, request_id?}   (at least one of model pair / effort)
  → ack {detail, model_label, effort}
child_recall     {job_id, command_id}            → "steering recalled"
child_pause      {job_id, reason?}               → ack {detail: "paused"}
child_status     {job_id}                        → payload (see 3.5)
job_cancel       {job_id, mode?}  (EXISTING)     → now routes task rows through comms.cancel(by=…)
```

**Mesh capability tier (`network/types.py` `INNER_OP_CAPABILITY`).** Over a
peer link every op arrives wrapped in `net_forward`, and an op with no row is
refused closed (`unknown_op`); the totality guards in
`tests/unit/network/test_authorizer.py` fail by name without one. Each child
op rides EXACTLY its parent-level sibling's capability — a peer may never do
through a child what it could not do to the parent with the equivalent verb:

| Op | Capability | Mirrors | Why not weaker |
|---|---|---|---|
| `child_input` | `prompt` | `prompt` | operator-grade input; `resume: true` + `model` relaunch a child, the same act as prompting the parent into spawning one |
| `child_set_model` | `prompt` | `set_model` / `set_effort` / `peer_set_model` | identical effect: choose what a runtime runs on |
| `child_recall` | `steer` | `recall_steer` | unsends one queued steer, one level down |
| `child_pause` | `stop` | `job_cancel` / `cancel_subagents` | ends work in flight; resume is `child_input {resume}` on `prompt`, so `stop` alone cannot bounce a child |
| `child_status` | `view` | `job_trajectory` / roster rows | read-only; the roster already carries model label, effort, `session_id` and the four composer facts at `view` |

The runtime arm stamps a forwarded `child_input` with the connection's
`owner_typed`/`mesh_origin`/`input_surface` exactly as `prompt`'s arm does (§8).

**Replay idempotency.** `child_input` dedupes by `(job_id, command_id)` on the
owner (`ServingSessionHandle._child_input_acks`, the twin of `prompt`'s
`_prompt_commands`): a second delivery of the same pair — the relay re-sending
a frame whose ack it lost — awaits and answers the ORIGINAL ack; the child is
never steered twice. A refused send leaves no entry, so its retry is re-judged.

#### Per-transport answer shapes (what a client actually parses)

The ONE implementation answers a dict; each transport wraps it differently.
These are the shapes on the wire today — clients parse these, not the abstract
rows above.

| Op | Control socket (`AttachClient` frame) | Desktop HTTP (`CRUDResponse.result`) | Relay `POST /api/sessions/{sid}/command` |
|---|---|---|---|
| `child_input` | `{op:"ack", req, detail, job_id, outcome, resumed_from?}` | `{status:"admitted", command_id, job_id, outcome, resumed_from, detail}` (`ChildMessageReceipt`) | `{ok:true, detail, job_id, outcome, resumed_from?}` |
| `child_set_model` | `{op:"ack", req, detail, model_label, effort, effort_choices}` | `{detail, model_label, effort, effort_choices}` (`ChildModelReceipt`) | `{ok:true, detail, model_label, effort}` (no `effort_choices`: read `child_status` after the ack) |
| `child_recall` | `{op:"ack", req, detail:"steering recalled"}`; a row already drained is an `error` frame (`RuntimeError` text) | `{recalled: bool}` (`ChildRecallReceipt`; `false` is an answer, not an error) | `{ok:true, detail:"steering recalled"}` / `422 {error}` when already drained |
| `child_pause` | `{op:"ack", req, detail:"paused", job_id, outcome:"paused"}` | `{detail:"paused", job_id, outcome:"paused"}` (`ChildPauseReceipt`) | `{ok:true, detail:"paused", job_id, outcome:"paused"}` |
| `child_status` | `{op:"result", req, data:{…§3.5 payload…}}` | the §3.5 payload itself (`ChildStatus`, `extra=allow`) | `{ok:true, status:{…§3.5 payload…}}` — the payload is NESTED under `status` |

Refusals carry the same `code` token on every transport; the HTTP status
differs: control socket → `error` frame `{message, code, resumable?, job_id,
error_code:"child_input_refused"}`; desktop → `404` (`unknown_job`,
`foreign_job`) / `409` (`child_not_live` + `resumable`, `attachment_missing`,
`model_refused`) with `{error, code, resumable}`; relay → `404`
(`unknown_job`, `foreign_job` — the relay refuses a job it can place under
another session BEFORE any frame) / `409` (`child_not_live` + `resumable`) /
`422` (everything else, `{error, code?}`). An owner from before the family
answers `unknown op: 'child_…'` on every transport.

Validation (`validate_control_frame`): `job_id` non-empty string (as `job_cancel`
`:553-561`); `child_input` text/images/`_input_annotation`/`_delivery`/
`ContinuationCommand.from_json` exactly as `prompt|steer` (`:319-347`);
`child_set_model` requires `provider`+`model_id` together or `effort` alone.

Error codes (ack `error` frame `message` + additive `code`): `unknown_job` (no
record after alias resolution — `comms._record`, `:2433`), `child_not_live`
(+`resumable: bool`), `foreign_job` (job exists in the job table but is not in
this session's subtree: `comms._hub_targets` scoping, `builtin.py:37930`),
`attachment_missing` (409, `document_blocks` raise, `server.py:396`),
`model_refused` (`validate_model_selection`/audio-capability refusal — reuse the
parent's admission words), `oversized` (900 kB frame, existing).

### 3.4 Implementation sites (core)

1. `harness/comms.py` — new public methods, the single implementation:
   `operator_input(job_id, message: Message, *, delivery, resume, model, surface)
   -> Delivery+job_id`; `set_model(..., by="operator")` and `resume_async(...,
   by="operator")` skip `model_may_choose_tier` when `by == "operator"`
   (`:2660-2690`, `:3650-3654`, `:3721-3725` — the gate is documented as the
   model's, `subagent.py:1006-1020`); `recall_steer(job_id, command_id)` →
   `record.child.recall_steering` by id (pattern `serving.py:9379-9397`);
   `child_status(job_id)`. Extend `ChildSession` protocol (`:489`) with
   `recall_steering`, `queued_steering`, `is_streaming`, `model`,
   `set_model` — the docstring says new coupling goes here first.
2. `session/runtime/serving.py` — `ServingSessionHandle.child_input/child_set_model/
   child_recall/child_pause/child_status` (`@_on_session_loop`), decoding
   attachments with the SAME helpers the parent uses: `_image_blocks_async`,
   `_audio_blocks`, `document_blocks(files, model=<child's model>)`
   (`serving.py:6119-6136`; `server.py:396`). Build
   `Message.user(text, images, audio, documents, id=command_id, input_mode=…,
   input_path=…)` (`harness/types.py:1251`) and stamp the marker (§3.2).
   `job_cancel` (`:12878`) gains the task-row branch via `comms.cancel(by=…)` —
   the condition its docstring sets.
3. `session/runtime/server.py` — five `if op == …` arms in `_dispatch` after
   `job_cancel` (`:10268-10285`), getattr-probed like it; `input_surface`/
   `owner_typed`/`mesh_origin` derived from `authority` exactly as `prompt`
   (`:9553-9574`).
4. `mobile/types.py` — `ControlOp` literals + shape checks.
5. `mobile/attach_client.py` — `child_input/child_set_model/child_recall/
   child_pause/child_status` (siblings of `admit_prompt` `:3895`, `watch_job`
   `:2690`). `session/attached.py` — same names on `AttachedSession` so the TUI
   calls `self._session.child_input(...)` whether owner or follower; owner
   `Session.child_input` is a 5-line delegate to a new `harness/child_input.py`
   that `ServingSessionHandle` also calls (one decode path, two hosts).
6. `server/features.py` — `"subagent_messaging": 1` in `static_feature_flags`
   (`:94`), next to `subagent_trajectory` (`:625-644`); the relay's
   `_feature_flags()` (`daemon.py:8059`) republishes it, so the phone keys on the
   same fact.

### 3.5 Snapshot and streaming state

- `JobState` (`session/frontend_state.py:3134`, `extra='allow'`) gains additive
  `streaming: bool`, `queued_steers: int`, `input_ready: bool` (live and
  accepting input without resume), `paused: bool`. Filled in `from_job`
  (`:3407-3433`) from `comms` (`child.is_streaming()`, `session.py:8023`;
  `len(child.queued_steering())`). Pushed on the existing `frontend_update`
  channel — no polling; bytes are trivial.
- `child_status` payload (on demand: reader open, after a `child_set_model`
  ack): `{job_id, status, live, paused, resumable, streaming, queued_steers,
  model: {provider, model_id, label, requested_label, display_name?},
  selected_model: {provider, model_id, label, display_name?}, effort,
  effort_choices: [...], audio_capable: bool, session_id}`. `model` is the
  EFFECTIVE spec — the one actually serving, fallback included
  (`Session.effective_model`), the same spec the parent snapshot paints;
  `selected_model` is the SELECTED spec, what `/model` changes (a settled child
  has no live child to read, so `selected_model` mirrors `model`'s selector and
  carries no guessed `display_name`). `effort`, `effort_choices` and
  `audio_capable` come from the effective spec; `requested_label` remains the
  launch pin (`job.requested_model_label`). `label` remains the exact
  selector, not a display name. `display_name` is presentation metadata only:
  the same resolved `ModelSpec.display_name` the parent snapshot exposes for
  its own model, here for the reported `provider`/`model_id` pair. Fall back to
  `label` if the name is absent or null (e.g. an older runtime or a settled
  child with only its selector retained). Status does not fetch model
  metadata. Effort rungs are per-model, so they are NOT folded into every frame
  (the brief's frame-size concern, `frontend_state.py:3188-3196`).
- Mobile `SubagentRow` (`types.py:909`) gains `transcript_seq: int`,
  `streaming`, `queued_steers`, `input_ready` (additive dataclass fields; the
  projection already fills `status`/`model_label`/`effort`, `projection.py:4255-4312`).
- Resume re-keying: the ack's `job_id` is canonical. `comms._aliases` makes the
  old id resolve (`:1538-1554`), `job_trajectory` answers `detail_job_id`
  canonical (`serving.py:12850`), `_open_subagent_view` canonicalises
  (`app.py:40527-40529`). Rule for every client: after `outcome: resumed`, re-key
  the page, draft key and watch to the returned id; keep the old id only as a
  back-reference.

### 3.6 Desktop HTTP routes (`server/routes/desktop_sessions.py`)

| Route | Body | Control op |
|---|---|---|
| `POST …/children/{child_id}/messages` | `Prompt` (`:1414-1462`, verbatim incl. `files: FileRef`) + `resume?: bool`, `model?: str`; `mode` ignored (always steer) | `child_input` |
| `POST …/children/{child_id}/model` | `{request_id, provider?, model_id?, effort?}` | `child_set_model` |
| `POST …/children/{child_id}/recall` | `{request_id, command_id}` | `child_recall` |
| `POST …/children/{child_id}/pause` | `{request_id, reason?}` | `child_pause` |
| `GET  …/children/{child_id}/status` | — | `child_status` |
| `POST …/jobs/{job_id}/cancel` (EXISTING `:6864`) | — | `job_cancel` |

Attachments: `POST /v1/desktop/attachments` is content-addressed and not
session-scoped (`:4706-4719`), so uploads need no change; the owner resolves
digests with `document_blocks` and the child's attachments route (`:4516`)
already serves the bytes back. `messages` uses the same announce/receipt journal
as `:5048-5058` keyed by `request_id`.

### 3.7 Mobile relay (`mobile/daemon.py`)

New ops ride the existing `POST /api/sessions/{sid}/command` body — `op` +
`job_id` in the body, **not** optional `job_id` on `prompt|steer`. Reason: the
relay has `prompt`-specific cold-wake, skill-expansion and busy-refusal branches
(`:10565-10710`) that must not fire for a child, and a new op fails closed on an
old runtime (`unknown op`) rather than silently steering the root. Capability:
`capabilities.features.subagent_messaging` via `_feature_flags()`. Child reads
stay on `GET …/agents/{job_id}` and `/history` (`:9617`, `:9636`).

## 4. TUI

Composer dock retargets when `SubagentView` is open; the view stays the same
"mode of this screen" (`app.py:40506-40513`).

- `_open_subagent_view` (`:40506`): replace `_set_composer_read_only(True)` with
  `_set_composer_target(job_id)`; `_close_subagent_view` (`:40625`) restores
  `None`. The composer keeps its draft per target (`dict[str|None, str]`).
- `on_editor_submitted` (`:26745`) / `_submit_prompt` (`:36260`): when a target is
  set, build the `Message.user(...)` exactly as the parent steer path does
  (`:36369-36378`) and call `self._session.child_input(job_id, message,
  delivery=mode, resume=<node not live>)`. Paint the echo row in the
  `SubagentView` (actor "You"), not the main transcript; the hub_receipt marker
  makes the durable row render identically on replay.
- Esc recall (`recall_steering` path at `:12040` attached / `:12611` owner):
  with a target, `self._session.child_recall(job_id, message.id)`.
- `/model`, `/effort`, `action_cycle_effort` (`:47227`, `:48873`, `:50324`): with
  a target, route to `child_set_model`; the status strip's model/effort cells show
  the child's `model_label`/`effort` from `comms.node(job_id)` with a `⇢ <label>`
  prefix so the band never reads as the parent's.
- Stop (`action_interrupt` `:27728`, `action_stop` `:28147`): with a live target →
  `child_pause`; show the parent's own Stop only when the parent is streaming and
  the child is not (two-stage, like the TUI already stages `Esc`).
- Paste attachments: unchanged pipeline (`attachments` arg of `_submit_prompt`).
- Copy: replace `READ_ONLY_NOTE` footer (`subagent_view.py:208`, `:2474-2481`) with
  state notes — `tui.subagent.composer.live` ("message this subagent · Esc recalls
  a queued steer"), `.paused`/`.settled` ("sending will resume this subagent"),
  `.pending` ("queued until it starts"), `.unsupported` ("this runtime predates
  subagent messaging"). Keyed in `local_operator/i18n/catalogues/en/tui.json`
  per `docs/I18N.md` §Add a string; never reword existing keys.
- STT: absent in the TUI today and stays out of scope here (state it in the PR).

## 5. Desktop

- Host hook `use-child-composer.ts` (new, beside `use-child-transcript.ts`)
  returning `MessageInputProps` for `MessageInput`
  (`shared/components/composer/message-input.tsx:590`): `onSendMessage` →
  `subagents.message`; `conversationId` = draft key `subagent:<sid>:<jobId>`;
  `currentJobId`/`canonicalStop` → `subagents.pause` while `input_ready`;
  `isLoading` = `JobState.streaming`; `speechRegistrationId` =
  `subagent:<jobId>` (same Radient speech block the parent uses, `:583-584`);
  paste/drag handled inside `MessageInput` unchanged; `sendError` codes from §3.3;
  `placeholderOverride` for the resume state; `unavailable` when the capability
  is absent (`desktop-hooks.ts:650` family — add `"subagent_messaging"`).
- `sessionStatus` (`:1252-1337`): `frontend` = the child's snapshot shaped from
  `child_status` + the `JobState` row; `onCommand` = a child dispatcher that maps
  `/model <provider/model>` and `/effort <rung>` to `subagents.set_model`
  (the strip only ever dispatches those commands, `session-status-strip.tsx:87-93`);
  `effortEntities` = `child_status.effort_choices` instead of
  `commands.entities` (`chat-page.tsx:1535-1545`).
- Contract (`src/shared/desktop-contract.ts`): new ops `subagents.message`,
  `subagents.set_model`, `subagents.recall`, `subagents.pause`,
  `subagents.status` mapped to §3.6 beside `subagents.transcript`
  (`:2746`, HTTP mapping `:11841-11870`); register in the op lists (`:9085`).
- Reader (`run-child-reader.tsx`): replace `<ReadOnlyFooter />` (`:1209`) with
  the composer mounted under the `flex-1` body (`:823`, the column note at
  `:44` and `:296` explains why it must be a `shrink-0` sibling, not inside it).
  The reader's lineage path and header stay.
- Layout: add a `rightSlotSplit: boolean` preference (`ui-preferences-store.ts`)
  that `resolveRightSlotWidth` (`:1798`) honours as `floor(rowWidth/2)` when a
  child reader is open, clamped by `CHAT_PANE_MIN_PX`/`RIGHT_SLOT_MAX_PX`; a
  "Split evenly" toggle in the reader header. No cap change (§1 correction).
- i18n (`src/i18n`): add `ui.chat.run_details.composer.{placeholder_live,
  placeholder_resume, placeholder_pending, unsupported, split_toggle,
  actor_operator, actor_parent, resume_hint}`; leave `read_only_footer` in the
  catalogue (used by the no-capability state).
- `docs/run-sidebar.md` §5.6: rewrite to "read, navigate, and message this child
  with the same composer as the parent; Stop pauses (resumable); the parent's
  composer is unaffected"; §2.2 line 176-178 drop the read-only claim; §5.8b's
  "this pane has no composer" sentence goes.

## 6. Mobile

- Live child runtime: `useSubagentRuntime(sessionId, jobId)` in
  `src/features/session/` — subscribes to the session SSE the page already
  holds (`useSessionRuntime`, `[jobId].tsx:72`), and refetches
  `loadAgent`/`loadAgentHistory(after=)` when the child row's `transcript_seq`
  or `status` moves (§3.5). No second SSE route.
- `useComposer` (`use-composer.ts:172`): input becomes `{sessionId, jobId?}`;
  every `sessionId`-keyed store takes the compound key — `envelopeStoreFor`
  (`:240`), `readDraft/writeDraft` (`:352`, `:384`), `putBackPendingEcho`
  (`:439`), `stopTurn` (`:955`) — as `jobId ? \`${sessionId}#${jobId}\` : sessionId`
  so parent drafts keep today's identity. Send → `endpoints.command(sessionId,
  {op: "child_input", job_id, …})`; Stop → `child_pause`; Esc/unsend →
  `child_recall`; `ModelSheet`/`EffortSheet` → `child_set_model` with rungs from
  `child_status`.
- `commandOpSchema` (`src/contracts/schemas.ts:1939`): add the five ops
  (`job_id: nonEmpty`); `SubagentRow`/detail schemas (`:338-364`) gain the §3.5
  fields as optional.
- Page: mount `Composer` on `[jobId].tsx` with the same props the session screen
  passes; gate on `capabilities.features.subagent_messaging`, else keep the
  current read-only page with the `unsupported` sentence.
- Split view: on `layout.split` (`adaptive.tsx:92-107`) the session screen hosts
  `SplitView{list: parent transcript+composer, detail: child page}` when a child
  is selected, `paneWidth` = half; phones keep the push. The "stack panels"
  decision is revisited here on purpose — it predates a second composer.
- Fixtures: mock relay gains `child_input` ack (`injected|resumed` with a new
  `job_id`), `409 child_not_live`, `unknown op`. testIDs:
  `subagent-composer`, `subagent-composer-send`, `subagent-composer-stop`,
  `subagent-model-sheet`, `subagent-effort-sheet`, `subagent-split-toggle`.
- No i18n catalogue in mobile: copy modules get `subagentComposer.*` strings.

## 7. Sequencing and acceptance

**Order.** Core PR first (ops, routes, flag, `JobState` fields, docs) — clients
build against the wire below with mocks and merge after the core release ships.
Desktop and mobile PRs in parallel; TUI changes ride the core PR (same repo).

**Wire fixture (shared):** `child_input` ack
`{"op":"ack","req":…,"detail":"steer injected","job_id":"j-7f3a","outcome":"injected"}`;
resumed `{"…","outcome":"resumed","job_id":"j-9c21","resumed_from":"j-7f3a"}`;
error `{"op":"error","req":…,"code":"child_not_live","resumable":true,"message":"…"}`.

**Acceptance — core.** `child_input` with text+image+file+audio lands as ONE
user row on the child with the `hub_receipt{actor:"operator"}` marker and
`<operator-message>` model text; journaled with `actor`; parent receives one
coalesced notice; `delivery=queue` never cancels a running child tool;
`resume:true` on a settled child returns a new id and the alias resolves;
`child_set_model` by operator bypasses `model_choice` and lands at the next
call; `child_recall` removes the queued row; `job_cancel` on a task row stamps
`ended_by`; `features.subagent_messaging == 1`.

**Acceptance — TUI.** Opening a child's page gives a live composer with the
state note; Enter/steer chord/Esc/`/model`/`/effort`/effort-cycle/Stop act on the
child; closing restores the parent draft; attached (`lop attach`) TUI behaves the
same via `AttachedSession`.

**Acceptance — desktop.** Reader shows `MessageInput` with strip, STT, paste,
drag, send/steer/queue chords, Stop; split toggle yields equal widths at ≥1100 px
window (480+480 plus sidebar); drafts survive reader close/reopen per child;
no-capability backend shows the unsupported footer.

**Acceptance — mobile.** Child page streams (no manual refresh); composer with
mic, attachments, model/effort sheets, Stop; tablet landscape shows parent and
child side by side; phone pushes.

**Test matrix (unit + real-path QA, isolated HOME, synthetic ids).**
Positive: live child send / steer / queue / recall / pause / set_model /
set_effort / resume settled / resume paused with `model`. Negative: unknown
job (404), settled child without `resume` (409 resumable), child of another
session (`foreign_job`), ancestor/descendant outside scope, oversized frame
(>900 kB), missing digest (`attachment_missing`), audio to a non-audio model
(`model_refused`), old runtime (`unknown op` → unsupported sentence on each
surface), capability absent on relay (composer hidden), alias re-key after
resume (page, draft key, watch all follow the new id), parent notice coalesces
across 3 rapid sends. Real-path: desktop route via `curl` with a staged upload;
relay via `POST /api/sessions/{sid}/command`; TUI owner and attached frames.

## 8. Risks to watch

- Operator steers racing the hub's `<parent-message>` steer on the same child:
  both are `steer_message`; ordering is queue order — acceptable, but the journal
  must show both actors (why `actor` is mandatory).
- Resume cost: a settled child's "send" relaunches and replays its transcript;
  the explicit `resume` flag and the composer copy are the guard. Watch for
  surfaces that auto-set `resume:true` from a stale snapshot.
- `JobState` growth: three booleans + one int per row; measure a 50-row frame
  against `_MAX_LINE_BYTES` before merging (name the number in the PR).
- Bridge taint: `_to_child_message` stamps bridge taint from the *parent*
  (`comms.py:4295-4304`); operator input must stamp from the sending connection's
  authority instead — a reviewer should check this path specifically.
- Mobile compound keys: a missed `sessionId` key (e.g. `discardSessionDraft`,
  `use-composer.ts:1270`) silently cross-wires parent and child drafts.

## 9. Open decisions (operator)

None required. Decided here with rationale: Stop on a child = pause (resumable,
mirrors "stop then continue"); messages to settled children require an explicit
`resume` flag; new relay ops rather than `job_id` on `prompt|steer`; desktop gets a
split *preset*, not a cap raise; TUI STT stays out of scope.
