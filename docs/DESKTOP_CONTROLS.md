# Desktop control surface

This extends [DESKTOP_API.md](DESKTOP_API.md). It is a backend/transport contract,
not a claim that the desktop renderer or release is complete. The renderer still
must implement the destinations, authenticated stream relay, notification delivery,
reconciliation and visual acceptance. No version, package, PR or release is changed.

All routes below require the existing process-lifetime desktop bearer and exact
Origin policy and return no-store CRUD envelopes. A missing token is 401, an
unapproved Origin 403, and an unconfigured desktop capability 503. Validation
errors omit input values. Do not put credentials in URLs, slash arguments, logs,
renderer persistence or command receipts.

## Catalogue and dispatch

`GET /v1/desktop/commands` returns the shared `slash_commands.SLASH_COMMANDS`:
name, description, aliases, ArgumentMode, echo, consumes_prompt, prefixes_text,
argument_shape, argument_words, destination and execution host. There is no
desktop copy of the command list. The registry carries its destination; the
dispatcher only selects execution handlers.

The three text fields answer ONE question between them — is the text typed after
this command's word an ARGUMENT the command owns — which is what the messages
endpoint's admission rule and the composer's planner both read:

* `consumes_prompt` — free text destined for a model (`/goal <objective>`);
* `prefixes_text` — a value the composer can COMPLETE from a list (`/model gpt-5`);
* `argument_shape` / `argument_words` — the third source, for text the desktop
  VALIDATES or FORWARDS rather than completes. `argument_words` is the vocabulary
  the first token must come from, empty meaning any word:
  - `word` — one whitespace-free selector token (`/usage on`, `/stop now`).
    `/session --copy` is a `word` row with a one-word vocabulary
    (`argument_words: ["--copy"]`): the copy is terminal-only, so the command
    route refuses it with "--copy works only in the terminal; the /session view
    shows the ID" rather than opening the view and dropping the flag;
  - `provider` — one token naming a provider this install knows, so `/login
    openai` is the command and `/login zzz` is a message;
  - `subcommand` — `<subcommand> [name]`, the MCP shape, at most two tokens, so
    `/mcp logout` is the command and `/mcp logout seems to cause a crash` is a
    message;
  - `any` — the command owns its trailing text, whatever it says (`/rename
    <title>`, `/move <path>`, and every row the two booleans above already
    carry);
  - `none` — NO source at all: the booleans above are false for this row and no
    shape applies, so text after the word is a message (`/compact hello`, which
    the desktop runs and silently discards).

  A third kind of row publishes `any` for a text NOTHING consumes: the command
  route REFUSES it, so the text is neither prose nor a handler's input
  (`/credential <key> <value>`, answered with "Enter credentials in the masked
  credential form, not command text"). `none` there is what let a whole-draft
  `/credential <secret>` be admitted as a MESSAGE on `/messages` while the route
  refused the identical text.

  **Precedence**: `consumes_prompt` and `prefixes_text` decide FIRST and are the
  whole answer when either is true; the shape is asked after them for text
  neither can describe. A row the booleans carry publishes `any` rather than
  `none`, so reading the shape alone, or OR-ing all three, gives the same answer
  — `none` never means "ask the booleans". The field is emitted on every row
  (never omitted), so no consumer has to infer a default.

  **A row that offers a value list does not publish `none`.** `ArgumentMode`
  (`arguments` on the wire) says a space here opens a list, so the command takes
  text and the shape must name where that text goes. The two fields disagreeing —
  `optional` beside `none` — is what admitted a whole-draft `/credential
  <secret>` as a MESSAGE while the command route refused the identical text,
  which is a raw credential on a paid turn for any client that plans prose from
  this field. Pinned for every row, so a future entry cannot reintroduce it.

A renderer applying those fields reaches the endpoint's own decision; one that
does not read them keeps its own derivation instead (both keys are additive).
The two questions differ on purpose for a SELECTOR: `/usage more prose` is prose
for the admission rule, while the command route still forwards it as a panel
selection.

`POST /v1/desktop/sessions/{id}/commands` accepts the existing stable UUID
request_id, command, args and optional images. Every canonical name and alias is
accepted. Runtime actions return the real SlashResult. Interactive/native actions
return `kind: native_action`, `destination`, `session_id`, `args`, typed `fields`
and destination-specific `data` (sources, submit paths, scope and safety flags).
This is a **presentation request**, not a receipt that the window closed, clipboard
changed or a destructive operation happened. Native receipts are retryable under
the existing at-most-once receipt protocol; the renderer must consume one action
once per command receipt, not once per reconnect.

`GET .../{id}/command-entities?command=...&name=...` supplies current models,
model-specific effort choices, approval choices, teams and attachable profiles.
Team `name` resolves through `org_chart.resolve_org`, including nested teams and
unresolved nodes. Agent choices use the shared role/specialist/packaged-seed
resolver; ordinary chat agents are not silently offered as personas. Details for a
selected profile include its actual instructions/tool restrictions. `/team chart`
is navigation, not an attempt to attach a team named `chart`.

Defaults use the existing typed settings API; session model, effort and approval
mutations do not silently persist. `/approvals default ...` opens the default
editor for `tool_approval_mode` and explicitly leaves the current session alone:
that editor writes the file, which is where every NEW session reads the mode, so
a running session's gate is loosened only with the OPERATOR'S own consent —
`/approvals auto` typed in the console that owns the gate applies at once, and
from any other surface (an attached pane, this backend, a paired phone) it needs
a signature — see below. The file still tightens every running session at once,
which is the safe direction.

**The command route can tighten a running gate; loosening one needs the
operator's consent** (issue #1310). `/approvals auto` over
`POST /v1/desktop/sessions/{id}/commands` reaches the runtime through the same
client an attached pane uses, so it applies for any session the operator can sign
for — a presence gesture on this machine (Touch ID), or a paired phone's
signature. Who started the runtime has nothing to do with it. The refusal, when no
signature can be obtained at all, is **422** with
`{"code": "operator_authority_required", "message": <copy>}`, and the copy names
the levers the operator can actually use: the presence gesture on this machine
(Touch ID), a paired phone, or `--yolo` / `tool_approval_mode: auto` for a NEW
session. On a host whose anchor has not been installed yet the code is
`operator_authority_unconfigured` (a subclass, so a client keying on the base
code keeps working) and the copy names `lop operator install` instead of offering
remedies that cannot run. `/approvals ask`, a bare `/approvals`, every other
command and every non-approval op are unaffected. The CARD route answers the same 422 with `still_pending: true`,
because the card is still parked — it is not `409 no longer pending`, which
would say the question expired. Alongside `operator_authority_required` and
`operator_authority_unconfigured`, card and signed-door ask refusals can also
carry these typed 422 codes when local signing on this computer failed before
anything was sent: `operator_signer_unavailable` (the local key helper is
missing, unverified, or failed, including a key-lookup timeout),
`operator_gesture_not_completed` (the presence gesture was cancelled, timed out
at the signing prompt, or failed authentication), and
`operator_challenge_unavailable` (this computer could not obtain a fresh
challenge from the session). All three keep the card/ask undecided and carry
`still_pending: true` in the 422 detail envelope on both the gate card branch
and the signed-door ask (`question_id`) branch (`AttachedSession.bridge_decide`);
for `bridge_decide` this applies to both approve and deny because both words
are authority-increasing. Profile-action (`prv_`) approvals answer 422 with
`code` and no `still_pending` field. The app must present the refusal as an
ordinary command/card error rather than treating it as `409` expiry, must keep
the card answerable, and must not imply the mode or decision changed.
The frontend must obtain explicit default scope and premium-pricing consent in
its forms. Retain locally selected images while presenting an interactive action.

### All-command acceptance table

The backend census test invokes every row and every alias. “Native” below means
an actionable destination exists, **not** that its renderer acceptance is done.
Every UI responsibility in the last column still needs frontend implementation
and rendered verification.

| Command / aliases | Backend behavior | Frontend responsibility |
|---|---|---|
| help | Registry-backed `commands` destination | Searchable palette, aliases/arguments |
| exit / quit | `window.close`, unsaved guard, detach-only | Native close without stopping the runtime |
| clear | `transcript.clear`, view-only/history untouched | Clear painted rows only |
| copy | `transcript.copy`, history source and message/code/quote choices | Keyboard picker and clipboard |
| new | `sessions.new`, canonical creation endpoint, cwd field | New conversation, preserve current work |
| reload | `sessions.reload`, same canonical identity | Reopen/relaunch using installed runtime without resubmitting a turn |
| update | `updates`, capabilities source and retained identity | Existing updater/compatibility UI |
| resume / recall | `sessions.resume`, canonical list/source | Cold/live session picker and attach |
| rename | Runtime rename; bare name editor | Form and explicit-name receipt |
| fork | `session.fork`, canonical next-safe-boundary fork endpoint | Boundary explanation, child navigation, optional request once |
| model / models | ProviderController catalogue and runtime model change | Search/filter model picker, explicit default scope |
| effort | Model-specific entities and runtime effort change | Current choice/picker, unsupported model explanation |
| fast | Runtime control; native form marks premium pricing | Pricing warning and on/off control |
| theme / themes | `appearance`, desktop scope | Existing twelve-theme palette; terminal theme separate |
| provider | `providers`, central provider/auth sources | Provider grid, real states and method choices |
| settings / config | `settings`, full existing registry | Typed searchable editors, scope/reset |
| search | `settings.search`, web-search filter | Settings filtering and masked key entry |
| accounts | Central redacted accounts + account-specific removal | Account selection/confirmation and environment fallback |
| failovers | Selected/effective runtime models + configured default chains | Distinguish actual serving model from selected/default route |
| usage | ProviderController cached/live normalized reports and age/state | Freshness, quotas, partial/error/re-auth views |
| context | Runtime typed context result | Unknown vs estimate, breakdown display |
| analytics | AnalyticsStore aggregate/daily queries | Query controls and cost-knowledge rendering |
| goal | Runtime show/set/clear | Goal form; a set goal also consumes the request once (`goal_set`, same admission rule as team/agent) |
| loop | Runtime-local cancelable count/goal orchestration, snapshot state | Form, progress/judge state, cancel; never auto-answer gates |
| btw | Runtime completion, off-record panels, explicit adoption | Aside panel and adoption confirmation |
| compact | Existing runtime compact control/events | Pending/completed/error from canonical events |
| stop | Explicit target list/confirmation, canonical stop protocol | Current/selected/all picker; submit exact IDs |
| approvals | Runtime mode; explicit default editor writes the file, which loosens no running session but tightens every one. Loosening a RUNNING gate (`auto`) needs the operator's signature (Touch ID on this machine, or a paired phone) — not the spawner — and is refused 422 when none can be obtained; `/approvals ask` and the report always work | Session/default scope and confirmation; render the cell as-is, never as a failed command. Never surface the copy as "not supported" — it is a rule, not a gap |
| skills | Effective discovered catalogue and closed skill:// detail resolver | Catalogue/details; distinguish discoverable from selected |
| mcp | Effective source ownership, configuration, connections and grants | Server panel, forms, transport/downstream auth distinction |
| login | Central provider/method action and existing auth operation | Browser/input/cancel flow without renderer secrets |
| logout | Central provider/account selection and removal | Explicit confirmation; no implied environment removal |
| credential / cred | Masked form, runtime VariableStore operations | Secret input only, never composer echo/history |
| team / teams | Team registry/chart and runtime attachment | Team/request form; admission already consumes request once |
| agent / agents | Shared persona resolver and runtime attachment | Profile/request form; admission already consumes request once |

## Lifecycle endpoints

All paths start `/v1/desktop/sessions/{id}` unless noted.

- `POST /working-directory`: request_id and cwd, the live-session half of the
  terminal's `/move` and the same implementation. `cwd` resolves against the
  SESSION's current directory (`~` and `../sibling` accepted); the answer is
  `{cwd,label,outcome,will_wait}` with outcome `cold|rebound|unchanged`. The
  new directory is durable in BOTH `desktop.json` and the bridge's own `cwd`
  before anything is retired, and a refused move restores both. THE SUCCESSOR IS
  ENGAGED BY THE RETIRE FRAME, NOT BY THIS REQUEST: the runtime leaves by the
  `retiring` route, the viewer goes cold and the bridge re-engages eagerly, and
  the successor's bind is what republishes `frontend.cwd`.

  Two failure shapes, and the difference matters to the client. An ordinary
  refusal is a `409` carrying the session's own sentence (mid-turn, runtime too
  old to be moved, work that arrived during the retire, absent/unenterable path,
  unreadable/unwritable marker, another client attached, an older desktop
  window). An UNKNOWN owner outcome — the retire request left the process and no
  definitive answer came back, or a rollback could not run — is a `503
  {"detail":{"code":"move_outcome_unknown","message":...}}` (`code` and `message`
  ride under `detail`, the envelope every other error body on this API uses and
the one the desktop client reads): nothing is rolled back, the
  receipt stays pending, and the client reconciles against actual owner state
  before claiming either directory. The request is also at-most-once
  (`retry_safe=False`): a pending row is answered 409 indeterminate rather than
  re-executed, and a client that still wants the move mints a NEW id.

  EXCLUSIVITY IS BOUNDED, ON PURPOSE. A move retires the runtime and every
  attached facade then engages a successor from its OWN cwd, so the route refuses
  while another actual attach is registered (`409 … open in another terminal or
  attached client. Disconnect that client, then move again.`) and while a mounted
  desktop viewer has not negotiated the replacement frame (`409 … Update the
  desktop app, then move again.`). Several desktop windows behind ONE bridge are
  one attach and are unaffected. A TUI-initiated `/move` keeps the legacy,
  non-exclusive shape — mixed-viewer propagation is a non-goal of this release.

  Gated by `features.session_move >= 2` AND `features.frontend_replace >= 1`
  (the accepted directory reaches an already-mounted viewer through the
  `frontend.replace` frame, not through a same-sequence delta); `move` stays out
  of `OWNER_COMMANDS`, so a bare `/move` remains a native_action that asks the
  renderer to open its picker. Subagent children are separate sessions on their
  own leases and are NOT moved with their parent — a move mid-subagent leaves the
  child in the old tree.
- `POST /credentials`: action `list|store|forget`, optional key, secret value only
  for store, confirmed=true for forget. It calls the runtime's `credential_op`. Values
  never enter the command receipt database or transcript; only key names are
  journalled by the existing runtime. `/credential <anything>` is rejected rather
  than accidentally recording a secret — on BOTH routes, and for the same reason:
  `/commands` answers it with "Enter credentials in the masked credential form,
  not command text", and `/messages` refuses the whole-draft form as a command
  because the catalogue publishes `argument_shape: any` for the row. So the text
  reaches the masked form or nothing; it is never a message. Names-only listing
  does not expose values.
- `POST /mcp/credentials`: the MCP-only encrypted write, `{name, values:
  Record<secretId, SecretStr>, confirmed_replace: string[]}`. It is deliberately a
  SEPARATE route from `POST /credentials` above, which is the provider/session
  credential surface: this one stores into the encrypted secret store and never
  touches the retired plaintext file, never enters the `/credential` variable store, and
  therefore never joins the environment of every unrelated `bash` child. Every
  submitted ID is validated against the named server's own declared `${NAME}`
  references BEFORE any write, so an unknown server, a config FIELD name
  (`Authorization`), an undeclared ID, an extra field, an empty value or a
  missing replacement confirmation returns a coded refusal
  (`{name, saved_ids, failed_ids, code}`) with the stores unchanged — the
  `confirmed_replace` gate, the declared-ID check and the per-key validation all
  run before the first `store.set`. Replacement is confirmation-gated because the
  same secret can be shared by several bindings and sessions, so overwriting one
  is a decision the caller has to state. An oversized body never reaches the
  handler:
  the request model rejects it and the app answers **422** with
  `{"detail": "The request has invalid fields."}` (never the rejected input,
  which is why the app owns that response). One write CAN still land alone: a
  store failure part-way through a multi-key body returns `code:
  store_unavailable` with the ids written so far in `saved_ids`, so the caller
  sees exactly which keys landed rather than a whole-body rollback. The response
  carries `{name, saved_ids, failed_ids, code}` and never echoes a value. The
  owner's RPC is a dedicated `mcp_credentials` op, never a `mcp.control` argument
  — values must not reach the slash argument, the command journal, or a request
  receipt.
- `POST /fork`: stable request_id, optional message, boundary=`next_safe` (the
  historic form) or `at_entry` with `entry_id` (a cut at-or-before a named
  transcript entry). The runtime refuses compaction and uses `Session.request_fork`
  during a turn; otherwise it uses `fork_session`. This is the canonical
  complete-history fork at a safe boundary, not an arbitrary transcript rewrite.
  The parent is unchanged. **Every fork refusal the desktop route can produce is a
  `409`, not an owner outage**: the conversation's own state can refuse the cut —
  an `entry_id` this conversation does not hold, a point before the newest
  summary's anchor, an anchor the unpaired-tail trim would drop, a malformed
  interior the strict pairing check rejects (a tool result with no call, or an
  unanswered call with rows after it), a compaction in flight, and a second
  boundary fork while one is already pending — and each arrives as
  `409 {"detail": {"code": "fork_refused", "message": <that cause's sentence>,
  "reason": <one token>}}`. `reason` is the machine half a surface keys on to offer
  the right way forward without parsing prose; it is one of `entry_unknown`,
  `before_anchor`, `unfinished_batch`, `history_rewriting`, `compaction_pending`,
  `fork_pending`, `unmatched_tool_result`, `incomplete_tool_calls`, and it is empty
  (with `message` the generic sentence) when the owner names a cause this build does
  not know. For a refusal, `message` is character-for-character the sentence the
  terminal's `/fork` renders. The one fork-branch refusal that does NOT carry the
  code is the routed payload decoder's fail-closed shape check
  (`_fork_entry_target`), which this route cannot produce — it always composes the
  exact payload — so only a raw or newer runtime client can meet it, and it keeps
  the generic answer. An owner that could not be DIALLED at all is likewise still
  `503 runtime_unreachable`, whose body is the vetted outage sentence and never any
  cause's. A clone that FAILED is not a refusal — nothing about the conversation's
  state said no — so it keeps that same owner-outage answer, body included; the
  cause the owner reported rides the runtime frame's own `message`, which is what a
  client that renders it (the terminal) shows, and it deliberately does not reach
  that 503 body.
  The child gets a new canonical ID; optional message is admitted once using the
  same UUID, never both a boot-prompt sidecar and a renderer re-submit.
- `POST /asides`: request_id, text, optional previous aside_id, optional
  `subscription_id`. Completion runs on the runtime but does not enter
  conversation history. The model is told the request is off the record and that
  tools are unavailable; an aside answered by a bare tool call is retried ONCE
  with the call handed back to the model as an error, and a second such answer —
  or a retry that answers nothing at all — returns **409** `aside_unanswered`
  rather than an empty string. A settled answer with no text at all is refused
  the same way as **409** `aside_empty_answer` instead of being stored as a
  finished exchange, because an empty assistant turn is complete, adoptable and
  paints as no answer and no error. Either refusal DROPS the refused request's
  own entry: a question with no answer is neither continuable nor adoptable, so
  the readback stays clean. What the retry then does depends on which ask
  failed — a fresh ask (a new `request_id`, no `aside_id`) starts a clean entry,
  while a refused CONTINUATION releases its panel's prefix, so retrying with
  that panel's `aside_id` resumes it. A retry that instead names the dropped
  entry's own id as `aside_id` is refused **409**: the store no longer holds it.
  The answer is also streamed to the caller as live-only `aside_delta` frames
  (`{"aside_id",
  "delta"}`, `replay: false` — never replayed, and never entering the
  transcript); those frames are PROGRESS, and the POST response's `text` stays
  authoritative. `subscription_id` is the id the session's `open` frame handed
  the viewer, and the frames go to THAT subscription ONLY — an aside is off the
  record, so another window on the same session sees nothing of it. Omitting it
  streams nothing (never a broadcast): a caller that named no subscription keeps
  today's request/response behaviour and reads the answer from `text`. RELEASE
  SKEW IS THE CLIENT'S TO HANDLE: `subscription_id` is accepted only by a daemon
  from the change that added it, and a daemon older than that answers **422** for
  any body carrying it — extra keys are forbidden repo-wide by the CRUD `Input`
  model, so the old daemon refuses the whole request rather than degrading the
  stream. A client must therefore send the field only to a daemon that knows it;
  the companion app change does that with a retry that drops it. A body with NO
  `subscription_id` is unaffected by the field's existence: the aside runs, the
  POST returns `text`, nothing is published (see
  `test_an_ask_that_names_no_subscription_publishes_nothing`). GET
  `/asides/{aside_id}` recovers a response after HTTP loss; DELETE closes a settled
  panel. A continuation temporarily owns its prefix so two panels cannot adopt it
  twice.
- `POST /asides/{aside_id}/adopt`: request_id and confirmed=true. Runtime adoption
  enforces its idle guard and durable-first ordering. A latch before any await
  prevents distinct request IDs from duplicating adoption. An ambiguous failure
  is not retried under another ID. Already completed receipts replay safely.
  Asides are memory-only, bounded to 64 panels, 16 exchanges each and one hour;
  HTTP shutdown clears them. They are not canonical/durable history until adopted.
- `POST /v1/desktop/stop`: request_id, exact targets[] and confirmed=true. All
  targets are resolved before stopping any. Cold targets report already_stopped
  without starting a process. Live targets call the canonical runtime stop protocol;
  stop_requested is acknowledgement, not an invented completed-exit receipt.
- `POST /interrupt`: request_id, and deliberately no `confirmed`. It stops the
  session's CURRENT WORK — the turn that is running and the child sessions it
  started — and leaves the session, its runtime and its process alone. This is the
  rung the desktop Stop button and Esc mean; `/v1/desktop/stop` above is the KILL
  SWITCH (deny gates, dispose, release the writer lease, unpublish, exit) and keeps
  that meaning, so a control promising "stop this session's current work" must not
  be wired to it. No confirmation field, because an interrupt destroys nothing and
  requiring one would make Esc useless.

  The answer is `{status, receipt, children_running, background_jobs, replayed}`.
  `receipt` is the RUNTIME's own sentence, returned verbatim: it counts what actually
  settled, names anything that refused to die, and names any card it refused (a
  press whose only effect was clearing a question that outlived its turn reports
  `no turn was running; refused 1 waiting prompt`) — all of which only the owner
  knows.
  `children_running`/`background_jobs` are read off the follower's published roster
  AFTER the press so a surface can word its own notice without parsing prose (job
  type `task` is a subagent the interrupt did reach; `bash` is a backgrounded job it
  deliberately never touched, and the remaining lever for those is the Jobs
  surface). An `idle` answer reports what IS running rather than zeros, so a build
  this rung deliberately spares stays visible beside the status.

  `status` is `interrupted` or `idle`; `idle` is a 200 and a SUCCESS — a
  cold session is NOT engaged to answer this, and one sitting idle simply has
  nothing to stop. "No owner" here means the SOCKET is down, not that the viewer is
  cold: a session mid-refresh holds a live, serving runtime while its event feed
  resyncs, and it must be interrupted rather than answered `idle`.
  `interrupted` is a CLAIM that work was stopped, so the route answers
  `idle` whenever nothing would be: it reads the follower's published roster first
  and skips the owner call entirely when there is no live turn, no parked card, no
  running `task` job, no running goal loop and no goal between two turns (its judge
  state is `judging` or `continuing`). (A running backgrounded `bash` job is
  deliberately NOT one of those terms — this rung never touches one, so a session
  whose only live work is a build has nothing to interrupt.) A parked card with NO
  live turn is the exception that must still run, because that orphan is what the
  abort's deny-first ordering exists for; its press reports `interrupted` with a
  receipt naming the refusal. The receipt is `""` for `idle`, because there is no
  owner sentence to report and an invented one is the same overstatement the receipt
  itself is written to avoid.

  A press that stops a turn, a loop or a goal between two turns also holds the
  standing goal: it stays set, its judge state reads `waiting`, and neither the judge
  nor the recovery check continues it until the user sends a message, answers a
  question card, or sets the goal again. The hold survives a restart. An abort the
  harness makes for itself does not hold the goal.

  The runtime op it maps to is the existing `abort` control frame
  (`AttachedSession.interrupt` → `AttachedSession.abort` → `ServingSessionHandle
  .abort`), named `interrupt` end to end because on this surface `stop` already means
  "end the process" and a route one letter from it is a trap. Receipted
  `retry_safe=true`, so a retry after a lost response is safe and re-executed rather
  than left INDETERMINATE; the same request_id with a changed body is a 409. No
  ladder: a second press is a second interrupt, a no-op because nothing is left, and
  the control leaves the screen when `busy` goes false. Codes: 401 missing/wrong
  bearer, 403 disallowed or browser-originated Origin, 404 an unknown OR malformed
  session id (the id validator raises KeyError; 422 is reserved for the BODY's shape,
  a non-UUID request_id or an extra field), 503 an unconfigured desktop capability or
  an unreachable owner. Gated by `features.session_interrupt` — its own key, NOT a
  bump of `lifecycle`: a backend that can stop a session but cannot interrupt a turn
  must keep `/stop` working and must not be told it can interrupt, and a renderer
  that does not see the key hides its Stop control instead of firing a request an
  older backend answers 404 or, worse, wiring it to `/stop`.

`/loop <count>` uses the standing goal, max 25 iterations; `/loop <goal>` keeps an
ephemeral goal and uses the shared terminal judge protocol. The shared prompts,
verdict parser and count rules now live in `session/goal_loop.py`; terminal imports
remain compatible. The runtime waits for actual turn completion rather than HTTP
admission. It never answers gates. `--stop|stop|cancel|abort` cancels the driver and
only its own queued/active iteration; another frontend's manual turn is not cancelled
as collateral. `--clear` is the other half and is deliberately NOT a cancel: while the
driver runs it answers `a loop is running — /loop --stop to stop it first` (code
`loop_running`) and changes nothing, and when nothing runs it REPLACES the published
state with `{"status": "idle", "completed": 0}` and checkpoints it, which is what a
desktop surface dismisses and what keeps a restart from restoring the cleared run.
That refusal is a `409` carrying the sentence, like `loop_busy` — the client never has
to read a receipt to tell it from a success, which is what `POST …/commands` answers
for it (round 1 review, MINOR-4: the code rode a 200 error receipt before).
`/loop status` reads state. The canonical frontend snapshot carries
loop status/count/reason. A viewer detach does not stop/restart it; runtime teardown
cancels it, and a replaced runtime labels a retained active checkpoint interrupted
rather than automatically spending more tokens.

`/goal --clear` clears the standing goal (the bare words `clear|none|reset` still
work). It is stored nowhere and starts no turn: the receipt is the whole effect — and
it NAMES the goal it removed, because a standing goal is invisible in the UI and
there is no undo — and the argument is matched as a WHOLE, so `/goal --clear the
flaky job` remains an ordinary objective. A bare `--token` that names no flag of the
command is refused rather than stored (`/goal --stop` used to become the standing
objective), which is the one deliberate behaviour change: a goal whose text is a
single `--word` is no longer accepted.

### The judged goal: what ships

This is the shipped behaviour of the judged-goal record, stated here because the
design notes it was built from are not in this repository and parts of them were
superseded during review. The code is the authority. The strings below are
constants in `session/goal.py` and `session/goal_judge.py`.

* **Bare `/goal` has two shapes, one per kind of host.** A terminal that OWNS the
  session opens the goal card (`tui/widgets/goal_panel.py`) and prints nothing. The
  card shows the objective, the judge line (`judge: <state> · run <n>`) and the
  settled list. Its two keys are `d` (done) and `c` (clear, which takes two presses
  because there is no undo). A follower, the runtime and the desktop print
  `goal_report`'s one line instead: `goal: <text> — active`,
  `goal: <text> — done; /goal --dismiss clears it`, or
  `no goal set — /goal <text> to set one`. An attached terminal's card draws its
  status, judge and history from the frame, and hides the two keys, because they
  write the owner's record.
* **The flag forms** are `--done` (settle it and record it), `--dismiss` (clear the
  text of a goal that is already done; the history keeps it), `--history` (the
  settled list, newest first) and `--clear` (delete it and record nothing). A flag
  must be the WHOLE argument. None of them starts a turn. A host that neither owns
  the record nor can route the command says
  `the goal record belongs to the session's owner — /goal --clear, --done, --dismiss and --history run there`.
* **Setting a goal starts a new life for it.** `/goal <text>`, `lop --goal` and the
  mobile relay all mark the goal `active`, give it a fresh judge token, and record a
  still-active predecessor as `superseded`. A goal that was already done stays in
  history. A goal set over a settled one is therefore judged and injected again,
  and it is not shown as done.
* **The `<goal>` prompt block is withheld once the goal is `done`.** The text stays
  for the surfaces to show, but it is not presented to the model as work to pursue.
* **A stall is announced once, on entry to `stalled`**, as a transcript notice on
  every host that runs the judge. There is one sentence for each cause:

  | cause | notice |
  |---|---|
  | three consecutive unreadable verdicts | `goal stalled: judge could not decide — send a message to continue` |
  | a reason this build cannot name | `goal stalled: auto-continuation stopped — send a message to continue` |

  A goal has no turn limit: a `CONTINUE` verdict always earns another turn, and the
  judge record's `run` is a count with no maximum. The judge publishes the cause as
  the record's `reason` (`STALLED_BREAKER_REASON`), so it is part of the wire
  contract, and every surface prints the same sentence. A record stalled by an older
  build can still carry the reason `stopped after 12 continuations`; surfaces print it
  as stored, and the goal resumes like any other stall.

The terminal's argument picker offers `--clear` on an empty `/goal `
argument while a goal is set, and `--stop` on an empty `/loop ` argument while that
terminal is running a loop. Both rows are `alert` rows, so one Enter FILLS the buffer
and a second runs it; the row is pre-selected, so without that gate the keystroke that
reads the standing goal would clear it.

In the terminal, `--clear` means what this host can mean by it: a loop RUNNING here is
the only loop state this host has (nothing is published), so `--clear` ends it with
the receipt `loop cleared — stopping after the current turn`, and with nothing running
it answers `nothing to clear in THIS terminal — no loop is running here`. The
owner-path refusal above is about the PUBLISHED state a detached runtime holds, which
this surface does not have.

## Configuration runs: `purpose` on `POST /v1/desktop/sessions`

A **configuration run** is the supervised session the Agents/Teams page starts to
author agents and teams by conversation. It is one additive field on the existing
create route and nothing else — the prompt, the follow-ups, the live view and the
stop are the existing `messages`, `events`, `watch` and `interrupt` surfaces,
unchanged. The design it implements lives in the UI repository
(`docs/design/agents-conversational-config.md`, PR #700).

`purpose: "agents-config"` (``Literal``; omitted means today's create byte for byte):

- **The origin is stamped BEFORE the marker.** The session is stamped
  `agent-config` in `origin.json` first and `desktop.json` second, because the
  marker is what materialises the session and the listing surfaces memoise the
  user-session verdict per id — a session classified in the gap would be cached as
  the operator's own. A run whose stamp did not take is REFUSED rather than created
  visible.
- **Hidden, but reachable.** `agent-config` is deliberately NOT in `USER_ORIGINS`,
  so the run is absent from the catalogue, `/resume`, the phone list, the attention
  feed, the first-run scan and the desktop search — and it is admitted through the
  desktop DOOR (`DesktopSessions.locate`) for snapshot, history, events, watch,
  messages and interrupt. The widening names exactly one origin, so `subagent`,
  `agent-shell` and every future hidden value are still refused; a rewrite to a
  "hidden but reachable" catch-all would admit every machine-made session.
- **The server owns the run's shape.** `cwd` is the config root (the client cannot
  name a path it cannot verify), the model is the configured default, no target and
  no draft are involved, and the client is REFUSED with `agents_config_client_fields`
  (422) if it sends any of the four — tolerance would let a renderer believe it had
  chosen a paid model for a run that used none.
- **Local only.** A create naming both `purpose` and `peer` is refused with
  `agents_config_local_only` (422): the registries a run edits are this device's.
- **Single flight per config root.** A create while a run's turn is in flight
  answers 409 `agents_config_running` carrying the active run's `session_id`, which
  is how a second window joins the run instead of starting a rival. Busy rather than
  merely resident: what a second run would race is a write, so a settled run frees
  the flight.
- **A bounded inventory, by name AND by op.** The run's declaration names `agent`,
  `team` and `skill` only (no `team_delete`, no shell, no file tools, no network), and
  `Session.set_tool_inventory(..., ops=...)` narrows each declared tool's own `op`
  values: `agent reset` and `agent sync` are dropped from the advertised enum and
  refused before dispatch, because they are ops of the `agent` tool rather than
  tools of their own — one overwrites instructions the operator wrote, the other
  fetches from the hub with their stored credentials. Both halves are one-way for
  the session's life, like the names.
- **A server-owned preamble** rides the volatile tail as the
  `<configuration-run>` system block (`session_factory.AGENTS_CONFIG_PREAMBLE`),
  not the frozen prefix and not the operator's custom instructions.
- Gated by `features.agents_config` — its own key, because an older backend
  answers the unknown field with a 422 (``Input`` is ``extra="forbid"``).
- **Skills (`features.agents_config_skills`).** `skill` is an opt-in tool
  (`tools/skill_tool.py`: `list`/`show`/`create`/`update`/`edit`, read tier like
  `agent`/`team`), absent from `DEFAULT_TOOL_NAMES` so no other session builds it;
  `apply_config_run_shape` merges it in after the declaration. It writes only
  `<config_dir>/skills` through `server/utils/desktop_skill_writes` (the
  `skill_write` routes' module). Every result fits the loop's replay bound
  (`harness/replay_bound.py`, 8 KiB): `show` pages a file by lines and `list`
  pages its rows, each saying where the next page starts. No write is built from
  text the model never received: `edit` makes exact `old_text` -> `new_text`
  replacements (unique match counting overlapping occurrences, all-or-nothing),
  and `update` replaces or removes whole only files short enough to show in one
  page (it also adds files; every file it does not name is kept). The session's
  credential mask is the second lossy view: `update` refuses to replace a file
  whose masked view differs from its bytes, and every write refuses text that
  adds the `[redacted]` marker (judged with the session's own `redact`). The fingerprint CAS is checked before the
  change is built and again under the storage lock. `create` refuses a name a
  built-in/external/project skill already has (Copy to my skills stays the
  operator's click). Built-in, external, project, bundle-form and unpulled-link
  skills are read-only; a hub-linked edit leaves the baseline untouched. No
  delete, publish or pull. The target skill reaches the run as text only, like
  agents and teams. Its own key because an older core has `agents_config` but no
  `skill` tool; the renderer also needs `skill_library`. The renderer's run-activity
  projection reads an op it does not know (`edit`) as a write once it landed.

Deliberately out of scope in v1: any conversational DELETE (no desktop op and no
page control deletes a profile or a team today), an undo, a model picker, and a
read that tells a page mid-run "a run is live" without attempting a create (the
409's `session_id` is the whole answer this backend gives).

## Provider and reporting endpoints


- GET `/v1/desktop/models?live=false|true&scope=all|usable&current=<provider>/<id>`:
  ProviderController initial/cached or live model catalogue, selectors, connectivity
  and listing errors. Connectivity means credential availability, not proof of a
  successful external inference request. `scope` defaults to `all` (the whole
  registry); `scope=usable` withholds the rows whose provider has no credential on
  this host while always keeping `current` (the session's own model). The response
  echoes `scope` and adds `hidden` — how many rows that filter withheld — beside
  the existing `credentials_known`, which is `false` when the credential store
  could not be read (the filter then withholds nothing, because "cannot tell"
  must not present as "you own no models").
- GET `/v1/desktop/usage?provider=...&live=false|true&refresh=false|true`: same shared
  ProviderController cache/account semantics as terminal usage. Reports carry age,
  quota data, unavailable/invalid-credential/partial states. Refresh requires live.
  Unsafe arbitrary provider error bodies are not returned.
- GET `/v1/auth/status`: provider accounts only, redacted identities/source,
  configured/refresh_due state and optional expiry. MCP DCR/grant rows have their
  own lifecycle and are not model-provider accounts.
- DELETE `/v1/auth/accounts/{id}`: removes that stored provider account, not sibling
  accounts or environment credentials; invalidates the shared model-listing cache.
- GET `/v1/desktop/analytics?since_ms=...&until_ms=...&session_id=...&days=...`:
  AnalyticsStore aggregate and daily series. The daily series explicitly reports
  all_sessions scope; it is not mislabelled as the optional aggregate session filter.
  The response also carries `session_names` (id -> human name) and `session_parents`
  (child id -> parent id), the store's two side attributes that a dataclass dump
  drops; a client uses them to label a per-session row and to indent a child under
  its root. `session_names` holds **only named sessions**: an unnamed one is ABSENT,
  not present-with-`""`, which is what makes a client's `name ?? id` fallback fire
  instead of painting a blank cell. Both are `{}` when the ledger carries no parent
  column, and the per-session figures stay OWN-scope — the payload hands over the
  edges so a client
  can re-partition, and never rolls a child's spend into its parent's column.
- GET `/v1/desktop/info`: the `/info` host read — `collect_snapshot(LiveState())`
  from `local_operator/info/`, run on a worker thread because the session probe
  blocks (~880 ms on macOS). It takes no parameters: there is one answer per host,
  which is why the command takes no argument at all. The snapshot is taken with **no
  session attached**, so its session-attached half (the agent counters, the subagent
  tree, the MCP probes, approval mode, skills) is reported as `null` — the unknown
  spelling, never `0`, because a host whose backend never attached a session must
  not paint "MCP 0 connected" as a fact. Those fields are facts about a SESSION and
  a client renders them from its own canonical frontend snapshot. This payload
  describes the MACHINE, which is why the panel labels it as the machine the app is
  connected to. `env.credential_keys` carries credential key NAMES only: never a
  value, length, prefix or environment value, and the read does not create the store
  it reads. Gated on `features.diagnostics >= 1`.
- GET `.../sessions/{id}/report?recent_limit=...`: one exact session's ledger report
  (`AnalyticsStore.session_report`) read in a single explicit transaction, so every
  figure comes from one WAL snapshot while the recorder may be committing behind it.
  `recent_limit` defaults to 12 and the store clamps it to 0..50. The three
  group-bys — `by_model`, `by_purpose` and `by_purpose_outcome` — are all
  **arrays** of objects, never maps: two of them are keyed by tuples JSON cannot
  carry, and the third is converted so one payload does not ship two shapes for
  one idea. `descendants_aggregate: null` and `tool_calls: null` mean the walk
  could not run and nothing was measured, which is not the same fact as zero.
  Gated on `features.diagnostics >= 1`.
- GET `.../sessions/{id}/failovers`: selected and effective runtime models plus the
  configured **default** chains. Defaults are labelled, not represented as a live
  provider's private cooldown/account routing state.
- GET `/v1/desktop/skills?cwd=...&name=...`: folder discovery with NO session — an
  explicit `cwd` (the literal `"~"` the desktop stores expands; absolute and
  existing, else `422 invalid_cwd`), the user's home when omitted. `session_id`
  keeps the session-cwd form (the `/skills` panel and released clients); `cwd`
  WINS when both are sent. Every answer carries `version`, a 16-hex digest of the
  runtime's skill-tree fingerprint, so a client can cache the vocabulary per
  folder and refetch exactly when the tree changes. Optional known-name body via
  the shared internal-URL resolver. This is discoverable scope, not a claim that
  every skill was selected into the current model prompt.

## MCP controls

GET `.../sessions/{id}/mcp` is a cold-safe effective-config read. A live runtime supplies
its own manager status. Rows report source, owned scope, transport/tool count and
separate downstream_authorization=`unknown`. Tool discovery or a healthy MCP
transport does **not** prove Google Workspace account authorization.

POST the same path accepts the closed `MCPControl` schema:

- `add`: name, scope global/project, either command+args[] or url; optional env,
  headers and oauth boolean. Env/header values must be `${NAME}` references,
  resolved at connect time from the encrypted secret store, and the legacy
  `credentials.env` value once used when the reference was definitively absent
  from that store is GONE (PR2b deleted the module that read it). A reference
  that cannot be resolved fails the connect naming the key; it never
  reaches the server as text. A doubled `$` (`$${HOME}`) escapes one to literal
  text. URLs reject inline credentials, query and fragment.
  Command arguments remain an array; no shell evaluation or whitespace splitting.
  Store secrets separately, through `POST /mcp/credentials`.

  Each server row also publishes `secret_refs: [{id, bindings: [{field, key}]}]`
  — the reference IDs its PRISTINE config declares and the destinations they are
  bound into, deduped by ID. This is metadata only: no template text, no literal
  fragment and no value. `environment_keys`/`header_keys` remain as INFORMATIONAL
  map keys and are never secret IDs — writing their values as credentials is the
  bug this metadata exists to prevent. `probe` additionally answers
  `secret_refs`, `credential_state: [{id, source: encrypted|missing|
  unavailable}]` and `key_submission_supported`; a server declaring no reference
  gets an honest setup sentence rather than a guessed field binding.
- `remove`: name, exact owned scope, confirmed=true. The existing ownership resolver
  refuses removal of foreign imported definitions and does not shadow them.
- `reload`, `connect`, `disconnect` use the session's existing manager. Disconnect
  requires confirmation. Read status to distinguish connecting from connected.
- `probe` resolves actual transport OAuth capability through existing core code.
  A statically incompatible stdio/API-key server reports false; otherwise list
  metadata remains unknown until probed. Do not offer HTTP OAuth as stdio setup.
- `login|logout|reauth` starts a runtime operation; logout and reauth require explicit
  confirmation. `status|cancel` takes operation_id. Operations are bounded, one grant
  at a time per runtime, timeout after five minutes, and keep the runtime resident.
  Credential deletion during reauth is reported even when the later login is
  cancelled. No grant tokens cross HTTP. Core OAuth owns callbacks, refresh locks
  and auth.db; desktop does not add a second store.

Rows also supply a session-prompt setup action to inspect server-supported setup
when downstream account authorization is server-specific. It is an offer for the
user to submit normally with ordinary gates, not an automatic setup-tool call.
Legacy Google token values are deliberately retained for user scripts.

### Settings without a conversation: `GET|POST /v1/desktop/mcp`

Everything above needs a session, and a session needs a configured model — so on a
fresh install the Settings page could not list a single server, and on a configured
one, editing a JSON file started a runtime and spawned every server in it. The
sessionless surface answers the same questions from the files on disk, gated on
`features.mcp_catalog`:

| Route | Body / query | Answer |
| --- | --- | --- |
| `GET /v1/desktop/mcp` | `cwd?` (absolute existing dir, default the user's home), `session_id?` | `CRUDResponse{result:{data:<catalog>, replayed:false}}` |
| `POST /v1/desktop/mcp` | `MCPControl` plus `cwd?` | the FULL catalog again, plus `operation: <McpOperation>\|null` — the op this request started or named. A REFUSAL is `409 {code, message}` and carries NO document, so a client that needs rows after one re-reads the GET |
| `POST /v1/desktop/mcp/credentials` | `MCPCredentials` plus `cwd?` and `header?` (the `add_key` form, below) | `{name, saved_ids, failed_ids, code, catalog:<catalog>}` |

The `code` vocabulary of that credentials route is the write's own, not the
control route's `409` set above: `saved`, `invalid_target` (an unknown server or id,
a key id no reference could name, a header the row may not take, more than one id
with `header`), `replace_confirmation_required` (an id already held and not listed
in `confirmed_replace`), `store_unavailable` (the encrypted store refused) and
`write_failed` (the CONFIG write was refused — the `add_key` bind could not be
written, so nothing was stored). All of them answer `200` with the rows to repaint,
because a refused write is a result the page renders rather than a transport
error.

`add`, `remove`, `test`, `login`, `reauth`, `logout`, `status` and `cancel` are the
sessionless actions. `connect`, `disconnect` and `reload` stay on the session route:
they are about ONE runtime's live connections, which a sessionless request has none
of. An invalid `cwd` is `422`; a refusal is `409 {code, message}` with a bounded
`code` and fixed copy per code, never exception text (a config error can quote a
credential). The codes are `exists`, `not_owned`, `project_scope_unavailable`,
`unknown_server`, `oauth_unsupported`, `grant_running`, `too_many_operations`,
`write_failed`, `mcp_starting`, plus `invalid_config` (the config layer refused the
SHAPE of a definition) and `operation_unavailable`, whose ONE sentence has to read
for two situations: a stale `operation_id`, and a live-only action on this route
(`connect`/`disconnect`/`reload`/`probe`) — hence "a refusal is `409 {code,
message}`" rather than "no longer available", which was only true of the first. An
owner from before this change answers the single
code `mcp_control_refused`, which renders the same generic sentence it always did.

**The catalog document** is one payload: `cwd`, `project_scope_available`,
`global_path`, `project_path` (null when the folder has no separate project file),
`status_source` (`config` or `live`), `session_id`, `servers[]` and `operations[]`.
The TWO fields that carry a project path mean different things, and are named
accordingly: the catalog-level `project_path` is the project's mcp.json FILE (what a
user can open), the row's `project_cwd` is the DIRECTORY that row's project scope
applies to.

`status_source` is `live` only when the overlay reached at least one row, and
`session_id` is echoed on the same condition, so the two never claim a live fact
that no row carries: it is "the session whose live facts were applied, `null` when
none were" — a cold, foreign or unloaded session, or a GET with no `session_id`,
all answer `config` + `null` rather than a failure or a dangling id.

A row carries the server's identity and where it came from (`source.kind`,
`source.path`, `editable`, `owned_scope` — `remove` is offered only when it is ours),
its `scope` (`global`/`project`, where it APPLIES) with `project_cwd` set iff
`project`, a `transport`/`endpoint` pair with a redacted URL when the URL carried
user-info, a query or a fragment, `status`/`status_reason`/`status_observed_at`/
`status_basis`, an `auth` block (`kind`, `signed_in`, and the state of each
`secret_refs` id), a `tool_count` with its basis and `last_seen_at`, and the closed
`actions` list — `test`, `sign_in`, `set_key`, `add_key`, `reauth`, `sign_out`,
`remove`, `connect`, `disconnect`. It is generated in `mcp/catalog.py` — the ONE row builder behind this route — so no
client derives any of it; `docs/fixtures/mcp-catalog.json` is a pinned sample of the
shape (with one row per status, one project row, one foreign-import row and a
running operation) for the UI's own parity tests, and a unit test fails if the
builder's fields and the fixture's drift apart. The legacy session route keeps its
own frozen row shape (`stdio`/`http`, the manager's status words) for desktop builds
that predate `features.mcp_catalog`; the only thing that crosses between the two is
the live overlay, translated by `live_facts_from_snapshot`.

Status is `connected`, `needs_sign_in`, `not_started`, `connecting` or `error`, and
`status_basis` says how it is known: `live` (a warm runtime), `probe` (an explicit
Test or sign-in ANSWERED it), `operation` (one is running right now, so nothing has
measured this server yet — `status_observed_at` is null), or `stored` (config, the
grant store, the encrypted store). The bases are kept apart so a client never draws
a settled result for an operation still in flight.

**Both timestamps are epoch SECONDS (a float), never milliseconds** — a client that
multiplies by nothing and hands one to a millisecond clock renders a date in 1970,
which is how "Worked 20700 d ago" happened. `status_observed_at` is set on `live` and
`probe` rows only: a `stored` status is not an observation, so it stays null there.
`last_seen_at` is the other time, and it dates the COUNT, not the status: it is set
exactly when `tool_count_basis` is `last_seen`, to the moment this machine last
listed that server's tools under its current config (the tool cache's save time — a
successful connect or refresh, in any process). It survives a daemon restart, which
is the point: after a reload it is the only honest answer to "when did this last
work?", and it is null whenever the count came from a live runtime or a probe
(whose time is `status_observed_at`) or when nothing was ever listed. A config edit
changes the digest the cache is keyed on, so an edited server has no `last_seen_at`
until it is reached again.

**Keys: `set_key` vs `add_key`.** `set_key` appears when the config declares
`${ID}` references (`auth.secret_refs` non-empty): the client asks for each listed
id and posts `{name, values:{<id>: <value>}, confirmed_replace?}`. `add_key`
appears INSTEAD of `sign_in` for a REMOTE server we own (`source.editable`) that
declares no reference, SENDS no credential of its own (no header that could CARRY
one, and no user-info or query in its URL) and is known to need a key: its config
says `auth.type: apikey`, or a Test in this daemon watched it answer 401/403 while
discovery found no OAuth authorization server. Such a row reads `auth.kind:
api_key`, `signed_in: false`, `needs_sign_in`, and never offers `sign_in` (which
could only fail with "No OAuth authorization server was discovered"). A server that
already sends a literal key header is never this row: it has somewhere its key
already travels, so it reads `not_started` (or whatever its probe measured) rather
than `needs_sign_in`, and its fix is the header it already has — `add_key` could
only bind a second one. A header counts as a place a key travels only when its NAME
can be one and the transport does not own it (it contains `key`, `token`, `secret`,
`credential`, `password`, `cookie`, `bearer`, `session` or `signature`, or `auth`
as a word — `Authorization` and `X-Auth-Token` count, `X-Author` does not):
`Accept` is invented by the protocol (every streamable HTTP client sends it) and
`X-Tenant-Id` says nothing about a credential, so a keyless server sending either
is still this row — it keeps `add_key`, and `status_reason` says why it needs a key
despite sending headers. The client asks for the header name (e.g. `Authorization`
or `X-Api-Key`), a key id (a `[A-Za-z_][A-Za-z0-9_]*` name) and the value, and
posts `{name, header, values:{<id>: <value>}}` — exactly one id. The server binds
`headers[<header>] = "${<id>}"` into the file that defines the server (only a
reference ever enters config), then stores the value; a refused store rolls the
binding back — including the FILE's own bytes, so a hand-formatted `mcp.json` comes
back exactly as it was. It refuses a header the server already sets (in ANY case,
since HTTP header names are case-insensitive), a transport-owned header, a foreign
row, and a row the catalog would not offer `add_key` on at all (an explicit OAuth
server, a server that already sends a credential header, a stdio server), with
`code: invalid_target` and nothing written. `add_key` is refused for the last of
those on purpose: a second credential header bound beside the one the server
already sends would look like a saved key while the server kept failing. After it
the row carries the new reference and offers `set_key`. The challenge observation
lives in this daemon's memory, so after a restart such a row reads `unknown` +
`sign_in` again until the next Test — and a connect that SUCCEEDS forgets the
observation, so a transient 403 that later cleared cannot leave the row claiming
`signed_in: false` + `add_key`.

**A key write or a grant action forgets EVERY cached probe**, not only its own row's:
a grant is keyed by the server URL (every folder) and a key by its id (every server
that names it), so a per-row drop left the same stale answer one folder or one
sibling server away. An operation already running when that happens settles
normally but records no probe, since it measured the facts that were just replaced.
A refused key write changes nothing and forgets nothing.

**A stored fact never claims `connected`** — a grant revoked upstream still reads as
signed in, so stored state is shown as "Ready". Precedence, first match wins: a
config that fails validation is `error`; a running operation on that server is
`connecting`; a live overlay; a probe within its 300 s TTL that still matches the
server's config digest; then the stored facts. A `test` is an OPERATION, never a
synchronous answer: it spawns one short-lived manager, connects NON-interactively
(a Test never opens a browser), records `tool_count`, and settles to `connected`,
`needs_sign_in` or `error`. One operation runs at a time (a second loopback OAuth
listener would fight for the callback port), each is bounded and cancellable, and
every spawned child is torn down inside the operation's own task — including on
server shutdown, which cancels and JOINS the operation, so the child is reaped
through the app's own teardown wherever the lifespan's shutdown runs (`SIGTERM`,
`SIGINT`, a programmatic uvicorn shutdown), and not under `SIGKILL`. Two limits, measured rather than assumed: a
`SIGKILL` runs no teardown at all, so a child that ignores its stdin stays until it
reads EOF and exits on its own (an ordinary stdio server does exactly that within
seconds), and a second cancel landing during teardown interrupts `disconnect_all`
before it closes the transports.

The list never starts anything. `session_id` overlays a runtime's live statuses
ONLY when that runtime is already bound and its folder is the requested one, inside
a 2 s bound; a cold, silent or foreign session degrades to the config answer with
`status_source: "config"` and `session_id: null` rather than a 503. That is why the
Settings page passes the active conversation's id when it has one (the run panel and
the list must agree) and nothing when it does not.

## Radient: narrow proxy, not another authentication authority

POST `/v1/desktop/radient` selects from a closed set of operations: account/prices,
credits/usage, provision/application.create, agent catalogue/detail/CRUD,
like/favourite/count controls, comments/CRUD, account.agents and the organization
reads (memberships.list, org_agents.list, org_teams.list, org_team.get,
org_skills.list, org_skill.get), local private Hub preferences (below), plus
`signup.resend`. Paths are assembled server-side from bounded identifiers. Query/payload keys are allowlisted per
operation. Mutations require stable request_id; DELETE additionally requires
confirmation. Redirects and oversized/upstream error bodies are refused. The id is
spent by the attempt that carried it — including an attempt ANSWERED WITH A REFUSAL —
so a client retrying a mutation after `radient_credential_refused` or
`radient_upstream_failed` must send a NEW request_id: replaying the old one answers
`409 "Request outcome is indeterminate"` about the attempt already recorded, not
about the retry. Reads carry no request_id and are free to repeat.

With `features.org_auto_sync: 1`, `org_auto_sync.get` and `org_auto_sync.set`
read or change this device's private Hub imports. Both require `account_id` (the
displayed account, not a credential selector) and `tenant_id`; the backend verifies
active Team membership. Both return exactly four booleans in `result.data`:
`{"team":true,"agent":true,"skill":true,"subscribe":false}` by default. Unset
categories inherit `hub.org.auto_enrol`, including prior opt-outs. `subscribe` is
separate: it follows later revisions of **future automatic downloads** only. It
never changes existing links or enables publishing. With all categories off the
choice is remembered but nothing downloads. Only enabling a category wakes discovery.

The write also requires `request_id` and a payload with the four desired booleans
plus `expected`, the four booleans last displayed. If that snapshot is stale,
HTTP 409 `org_auto_sync_changed` means nothing was saved: reload the choices before
editing again. A lost response can be recovered by replaying the identical request
with the same ID, without applying it twice. Older desktops can still use
`features.org_team_subscription: 1` and `org_team_subscription.get`/`.set` with
`{enabled}` for teams alone, preserving the other choices. Newer desktops must not
send the four-field selection unless `features.org_auto_sync` is present.

The backend resolves and refreshes the Radient credential through AuthStore.
Provisioned application keys are stored centrally and removed from the response.
There is no token getter, token exchange/refresh proxy, arbitrary URL or arbitrary
header operation. Reads of public prices do not require a Radient login. UI-owned
OIDC/refresh/keytar effects must be removed by the frontend implementation, not run
alongside this path.

Every refusal of that proxy answers `{"code", "message", "details"}` in `detail`,
and `code` is what separates the remedies — classify on `code`, never on status.
The organization reads (`memberships.list`, `org_agents.list`, `org_teams.list`,
`org_team.get`) carry the hub's frozen membership refusals through under their own
codes — `not_a_member`, `insufficient_role` (with `details.required` naming the
rank) and `team_plan_required` — because none of those is fixed by signing in
again; every other unrecognized 403 keeps `radient_credential_refused`.
`signup.resend` (`POST /auth/signup/resend`: email a fresh signup-credit claim link
to the account's own address; takes no payload, needs a `request_id`) has its own
two refusal codes for the same reason: `signup_resend_rate_limited` (HTTP 429 — a
link was requested recently; the server allows one per 2 minutes per account and 5
live links per email per day; "check your inbox, try again shortly", NOT a sign-in
problem) and `signup_resend_nothing_to_resend` (HTTP 409 — already verified or no
grant is waiting). 401/403 keep `radient_credential_refused`; 500/503 read as
`radient_upstream_failed`. The upstream route accepts a Radient OAuth JWT only —
an API key is refused with 401 — so the quota notice offers the button only to an
OAuth-signed-in account.
`radient_no_credential` (nothing is stored) and `radient_credential_refused`
(Radient refused this account's sign-in — including a grant the store knows is dead,
which carries `details.reason = "grant_invalid"`) both mean "sign in to Radient
again", while `radient_upstream_failed` means "retry" (`details.reason` names the
condition — `credential_unavailable` for a stored credential that cannot be produced
right now, `refresh_did_not_land` for a peer runtime mid-refresh — and
`details.upstream_status` carries Radient's own answer when there was one).
**Status cannot tell these apart, and a client that keys on it will misroute the
remedy**: the dead-grant class answers `401` where it used to answer `409`, and the
desktop plane's OWN 401 — this app's bearer, whose remedy is "restart or re-pair the
app" — is a bare sentence with no `radient_` code at all, so the two 401s on this
plane differ by `detail`'s SHAPE and nothing else. A bearer the store already
considers due for a refresh is never spent upstream: the proxy answers the classified
refusal rather than relaying Radient's 401 for a token it knows is stale — and when a
PEER runtime holds the refresh lease, the proxy waits for that peer's token, bounded,
before refusing, so a legitimately refreshing peer does not turn a page into an error.

The old Google integration UI writes GOOGLE_ACCESS_TOKEN, GOOGLE_REFRESH_TOKEN and
GOOGLE_TOKEN_EXPIRY_TIMESTAMP via `use-oidc-auth.ts`; no builtin backend reader or
Gmail/Calendar/Drive client consumes those keys. The only other UI references are
OAuth handlers, credential labels and badges. That legacy credential-acquisition
UI is replaced by actual configured MCP integration/grant management, **not** by
inventing a Radient integration endpoint or claiming Radient console scopes grant
Workspace access. Preserve stored keys; explain the separate MCP/server setup.

## Legacy Radient client compatibility

`providers/radient_credentials.py` is the shared compatibility resolver for legacy
server clients and the CLI push/delete paths. It uses canonical AuthStore precedence
(OAuth, login key, environment/legacy fallback and remaining core tiers), never a
copied credential file or another refresh store. Server callers reuse the existing
DesktopAuth store and its refresh lock; the synchronous CLI adapter is lazy and
uses the same resolver. Legacy key values remain untouched. An explicitly configured
foreign/gateway endpoint receives only its previous dedicated legacy key, never a
centrally signed-in Radient bearer.

The legacy model catalogue, speech, transcription and agent ZIP-upload consumers
now require the same bearer/Origin boundary in managed mode before using central
credentials. Standalone unmanaged servers retain their legacy access model.
The JSON transport includes `legacy.models` and `legacy.agent.upload`; the frontend
must also supply authenticated binary speech and multipart transcription relay as
part of its native media/stream integration. The JSON-only relay cannot be used as
though it already carries those binary media responses. This is an explicit remaining
frontend transport obligation, not a credential sync workaround.

`test_desktop_legacy_radient.py` exercises real legacy HTTP clients and the CLI delete
command against a threaded fake upstream: an AuthStore-only credential drives real
speech bytes, model listing and ZIP upload, while the old credential file stays empty.
It also checks managed auth/origin failures and that reflected upstream credentials
are suppressed by the existing HTTP error-body policy. Unit tests pin precedence,
custom endpoint isolation, legacy fallback and a single refresh across concurrent
server readers. The CLI retains its historical endpoint joining; no new remote API
compatibility is asserted by the credential change.

## Verification and remaining UI gate

`tests/e2e/test_desktop_controls.py` drives actual HTTP + canonical Session,
ServingSessionHandle/RuntimeServer/AttachClient, command census, secret lifecycle,
loop count/goal/cancellation, aside/adoption, fork, selected stop and real stdio MCP.
External model replies alone are scripted. Its interrupt case reproduces the reported
Stop-button defect (the old `command: "stop"` body answers a `native_action` while
the turn keeps streaming), then interrupts a real streaming turn, replays the receipt,
runs a SECOND real turn on the same session to show the session outlived it, answers a
cold session `idle` without creating a runtime record, and asserts the 401/403/404/422
shapes. Existing desktop session/spawn tests cover real detached subprocess admission,
stale gate answers, replay/reconnect, watch leases and HTTP restart.

`test_desktop_mcp_oauth.py` drives a real local HTTP MCP/OAuth issuer, real callback
listener, auth store and grant cancellation. Consent is simulated by a fixture HTTP
redirect, not a real browser or Google authorization. `test_desktop_radient.py`
drives a local fake upstream, 25 operations, real central refresh, key-storage side
effects and negative cases. It is not proof of real third-party account access.
Live third-party quotas/catalogues still depend on external credentials/services;
the adapter reuses their already-tested ProviderController authority.

The transport contract tests drive real loopback HTTP with an Electron IPC fixture,
not a native app. No renderer rendering, clipboard, updater, browser OAuth UX,
notifications, stream IPC delivery, screenshot or full desktop-parity acceptance is
claimed by this backend slice. Each matrix row's UI acceptance remains an explicit
frontend/design/QA gate before release.
