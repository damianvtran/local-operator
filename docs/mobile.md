# Mobile: drive every lop session from a phone

`lop mobile` turns the machine you run agents on into a phone-facing control
plane for every lop session on it. A single supervised daemon owns the web
surface; every interactive `lop` TUI registers with it over an authenticated
loopback control socket, so a phone can watch transcripts, steer a running
turn, answer approval and ask prompts, switch models and effort, run slash
commands, drill into subagents, and start new sessions.

For phone setup, recommend [Radient personal tunnels](tunnels.md) first.
`/login radient` supports both account creation and sign-in. The agent's
`guide://mobile` playbook verifies that selected account and its positive credit
balance, reads the current monthly quote (currently USD 0), then creates and
installs the authenticated tunnel. The phone uses Radient login; there is no
relay password to copy. Local password access remains available separately.

It descends from omp's mobile relay (`omp mobile`), with these deliberate
differences:

1. **One daemon, not two.** omp needed a content-blind relay because its
   sessions spoke an end-to-end-encrypted collab-room protocol the portal had
   to join as a guest. lop has no room protocol — the integration seam is the
   in-process `Session` object — so a relay process would add a port and a
   failure mode without buying anything. The daemon *is* the hub.
2. **TUI sessions are first-class, not invisible.** omp's honest gap was that
   a running terminal session hosted nothing the portal could see. Here every
   interactive `lop` instance registers itself automatically (publish record +
   control socket), so the phone sees and drives terminal sessions too.
3. **Model/effort/slash commands are in the control vocabulary from day one**,
   along with subagent drill-down and resume.

## Computer account-routing settings

The web session list opens **settings → Computer settings** for the relay's
computer. `GET /api/settings/account-routing` returns capability
`account-routing-v1` plus the canonical `retry.accountSelectionPolicy` row,
its effective value, default, labels/help and enum choices from the shared
settings registry. `PATCH` on the same endpoint accepts **only**
`{"value":"reset-soonest"}`, `{"value":"headroom"}` or `{"value":"fair"}`.
This is not an arbitrary configuration editor: caller-supplied key/path fields
and other settings are rejected. Both phone clients use this same projection;
the policy is never stored as a phone-local preference.

The existing relay authentication and origin gate applies before config reads
or writes. Invalid requests return `422` without saving; unreadable config
returns `409` without quarantining or replacing its bytes. Responses are
`Cache-Control: no-store`. A missing endpoint or unknown capability means the
relay cannot edit this setting: clients show unavailable instead of pretending
a save succeeded. Native clients must bind responses to the selected computer,
ignore stale reads/saves after switching computers, and disable edits while
disconnected or saving. Real backend persistence/routing proof is separate from
a native UI test running against a mock relay.

All three policies preserve an eligible, compatible, unexpired success-derived
local account lease before ranking. Changing policy does not reset provider,
model or effort pins. See the [failover guide](../local_operator/guides/failover/GUIDE.md)
for reset freshness/tolerance, legacy boolean compatibility and bounded cache
lifetime heuristics; no future cache hit is guaranteed.

## Security invariants

- **Every listener binds `127.0.0.1` only.** Radient supplies a tunnel and
  cloud identity gate in front of the daemon. Other remote-access options
  need an equivalent identity boundary; never use a wider bind.
- **The phone leg is HTTP + SSE, never WebSocket.** An identity proxy answers
  an unauthenticated request with a redirect to its login page, and a browser
  cannot follow a redirect on a WebSocket handshake. Every state push is a
  snapshot/repaint, not a delta — no delta protocol to drift.
- **The discovery record is the only key distribution.** A session's control
  key lives only in its `0600` record under a `0700` directory. Anything that
  can read the record is already the owning account; the daemon never learns
  a key it cannot read itself.
- **The password is never on a command line or in a log.** It comes from the
  Keychain (`security -i` over stdin), `LOP_MOBILE_PASSWORD` for containers,
  or the interactive `lop mobile password` prompt. Cookies are signed with a
  key derived from the password, so rotation invalidates every session for
  free.

## Components

### Discovery records — `~/.local-operator/run/mobile/<pid>.json`

Every `lop` process that hosts a mobile-reachable session (TUI, `exec`) plus
the daemon itself publishes a record at startup and removes it at exit:

```json
{
  "pid": 4242,
  "kind": "tui",                  // tui | exec | daemon
  "session_id": "…",
  "conversation_name": "…",
  "cwd": "/Users/damian/work",
  "model": "anthropic/claude-opus-5",
  "control_port": 52711,          // loopback JSON-lines socket
  "control_key": "…",             // 32 random bytes, hex
  "started_at": "2026-08-19T…",
  "heartbeat_at": "2026-08-19T…"  // rewritten every 15 s
}
```

The daemon scans this directory every 2 s and validates each record by pid
liveness — a SIGKILLed session leaves its record behind, and the heartbeat
catches a live pid whose runtime wedged. Publication is staged-write + rename.

A record whose owner is proven dead is **moved**, not deleted: `scan` renames
it into `run/mobile/reaped/<pid>.json`, and the attention classifier reads both
directories when it works out why a run ended. That is what makes a runtime's
death attributable even after a sweep has run — a deleted record left the
operator reading "the cause could not be determined" for a death that had a
recorded cause. The sidecar is bounded (newest 200 entries, 24 h) and is
invisible to discovery: nothing there is ever listed as a session.

A runtime that is **stopped** also leaves positive evidence, written by the
killer before the step it attests to: `<config>/sessions/<session_id>/runtime-stop.json`
carries the rung the stop ladder actually used (`socket` | `sigterm` | `sigkill`),
`deliberate`, the killer's pid/argv0/command, and the target's build. At the
SIGKILL rung the target is not executing and cannot record anything, so this
file is the only artifact that can say a stop was asked for rather than
narrated as a crash.

### The control socket

Each session runtime hosts a length-delimited JSON-lines socket on a random
loopback port. The daemon dials it with the record's key. Auth is a single
`hello` frame carrying the key (constant-time compare); the session answers
with a `welcome` snapshot and then streams events. One connection, both
directions:

- **daemon → session**: `prompt`, `steer`, `abort`, `set_model`,
  `set_effort`, `slash` (execute a slash command), `resume_session`,
  `new_conversation`, `approval_answer`, `ask_answer`, `snapshot`
- **session → daemon**: `welcome`, `delta` (assistant streaming),
  `tool.start/end`, `turn.start/end`, `notice`, `todos`, `subagents`,
  `approval_request`, `ask_request`, `state` (model, effort, cwd, name,
  streaming flag)

The daemon folds each session's stream into a bounded projection (transcript
tail, todos, subagent roster, pending requests) and re-serves it to phones.
When a session runtime's socket is unreachable but its record is fresh the daemon
shows it as *degraded*; when the pid dies the record is reaped and the
session is shown as ended (its history stays resumable).

### The daemon — `lop mobile serve`

- **Web server** (Starlette app mounted in the same process; uvicorn): serves
  the built SPA from `local_operator/mobile/web/dist/`, the REST API, and the
  SSE stream. Port from `~/.local-operator/mobile.json` (default `4098`),
  loopback only.
- **Registry watcher**: scans the record directory, dials new sessions,
  reaps dead ones.
- **Owned sessions**: sessions started from the phone run as supervised
  CHILD PROCESSES (`python -m local_operator.session.runtime.process`), each with
  its own pid and its own runtime — so a daemon restart costs the phone its
  view, never the session its work, and every phone-visible session (owned
  or terminal) has exactly one shape: record + control socket.
- **Auth**: signed cookie (`hmac-sha256(password, expiry)`) via
  `itsdangerous`-free stdlib signing; login form POST → 303, API → 401.
  `/healthz` is unauthenticated and asserts the gate.

### CLI surface

| Command | Effect |
|---|---|
| `lop mobile install` | Write the LaunchAgent, generate/keep the Keychain password, load, verify health |
| `lop mobile status` | Install state, health probe, registered sessions, log paths |
| `lop mobile start` / `stop` / `restart` | launchd control |
| `lop mobile logs` | Tail the daemon's and the session runtimes' logs (`--lines` applies to each file; `--follow` follows by name, so a log created or rotated mid-session is picked up) |
| `lop mobile password` | Set or rotate the password (interactive prompt; restarts the daemon) |
| `lop mobile uninstall` | Unload and delete the LaunchAgent (`--purge` also deletes the password) |
| `lop mobile serve` | Run the daemon in the foreground (what the LaunchAgent runs) |

Every action takes `--json`. Registration from the TUI/exec side needs no
install step: publishing the record is unconditional and free; without a
daemon listening the control socket just never gets dialed (bounded listen
backlog, no threads).

### The web UI — `local_operator/mobile/web/`

Vite + React + TypeScript + Tailwind v4 + shadcn-style primitives, built to
hashed static assets the daemon serves; nothing Node-related runs at
runtime. Theme roles come from the local-operator-ui palette contract (the
TUI's own dark/light brand themes included), mapped onto Tailwind `@theme`
roles (`bg-surface`, `text-ink-muted`, `border-control`, `text-accent`, …) —
never a raw hex in a component.

#### Live streams over a tunnel

The web store reads SSE with same-origin authenticated `fetch`, not
`EventSource`: it needs HTTP status codes and keepalive bytes to distinguish
routine rotation from a real outage. The gateway's **60-second security lease
is unchanged**. A clean EOF after at least five seconds reopens with at most
250 ms jitter without marking the retained view disconnected. Errors retry
from 250 ms with jitter and exponential backoff capped at ten seconds; a 503
honours `Retry-After`, bounded to thirty seconds. A 401 clears private browser
state and reloads into the normal login flow instead of retrying forever.

Every byte, including the unchanged `: keepalive` comment (now every fifteen
seconds), resets a 35-second silence watchdog. A stalled socket is aborted and
reopened. Returning to a visible page, a `pageshow`, or an `online` event also
reopens a stream silent for twenty seconds, or skips pending error backoff.
Only an outage lasting 2.5 seconds marks the view disconnected; the last good
projection stays visible. Recovery requires an accepted snapshot and a leg
continuously open for two seconds, so repeated seed-then-EOF failures retain
both their exponential backoff and truthful outage state. A bare HTTP 200 or
malformed snapshot cannot restore connectivity. Each connection's first snapshot
resets its version fence, so a restarted daemon's lower counter is still
authoritative.

Frames are full snapshots, not event deltas. The daemon retains one pending
projection per subscriber and sends at most ten per second, including the
trailing snapshot after a burst. List frames are spaced by 400 ms, shared
between subscribers where possible, and byte-identical frames are suppressed;
keepalives continue even when busy sessions cause only identical list frames.
The web validates snapshots in receive order before batching store notifications
per animation frame. In particular, version 9 followed by version 8 in one
paint must retain version 9; raw last-arrival coalescing would bypass that
version fence. The daemon's rate limits bound this parsing work. Event names and
JSON shapes are unchanged for native clients; transient reasoning rows are
previews, not one-shot commands.

List subscriptions linger ten seconds after their final mount and projection
subscriptions five seconds, avoiding navigation churn. After the last phone
projection stream closes, the daemon holds its attach client, watch count and
generation fence for a twenty-second reconnect grace. Returning cancels that
release without a second `watch`. A phone that really leaves can therefore
count as watching for up to twenty more seconds (including notification routing
and idle residency). Startup handoff remains separately bounded at sixty
seconds; session moves still use the existing viewer for `retire_if_pristine`,
so the relay never counts its own second connection against the move.

**Borderless phone chrome** follows
[`docs/design/mobile-relay-redesign.md`](design/mobile-relay-redesign.md): the
52 px list app bar plus 40 px filter strip replace the persistent footer;
Conversations, Questions, Past sessions, Projects, Library (capability-gated),
Usage, Appearance and Settings live in the navigation drawer. New is a
thumb-zone FAB; search expands in the bar. Appearance holds the persisted
wide-view and group-by-tag preferences. Every row has a visible More action
as well as its long-press and keyboard context-menu paths.

The session keeps conversation space for conversation: a two-line liveness
header replaces the separate status/working bands, a single status tray opens
asks/tasks/agents in in-flow sheets, and the composer is one elevated object
(field plus action/meta row). Directory, model/effort and spend/context keep
labelled tap paths. Pending decision cards and ask auto-open policy retain
their routing/lifetime rules. The ended/degraded banner takes the tray slot
above the composer instead of overlaying transcript rows; offline state is a
quiet subtitle reading the store’s `connected` flag with no extra grace.
The transcript’s `topInset` contract remains available for overlays in other
views, while this root view needs zero inset because it paints no health
banner over the conversation. Scroll-follow and pending echoes are unchanged.

New/changed copy is isolated in `relay.chrome`; old English values stay intact.
Scroll edges use 24 px scroll-linked fades (zero at unclipped edges), with
measured-bottom fallback where scroll timelines are unsupported. Sheet and
drawer share focus trapping, inert background and opener restoration without
portals; sheets remain visual-viewport anchored and add a decorative grabber
with downward drag dismissal. All fields retain the 16 px focus-zoom floor.

Screens, following branding.md §7's agent-output hierarchy:

- **Login** — minimal, brand mark, password field, 16 px inputs.
- **Session list** — one fixed-minimum-height row per session: name, compact
  tag/state/task/agent metadata and last folder segment (not an absolute path
  or repeated model label). New starts directly with the daemon-resolved
  directory. With the Unread filter selected, **Mark all read** rides above
  its sections and posts the listed receipts in one write (`POST /api/attention/seen`).
  It targets each displayed direct reply, not a newer result delivered between
  paint and press. For broad-only rows the badge supplies the current token.
  A later ambient result may therefore remain in the filter after reading the
  retained reply. A later direct reply supersedes it and stays unread.

  The list groups conversations under **Pinned**, **Unread**, **Running**,
  **Today**, **Yesterday**, **This week** and **Older**. Pins appear once, in
  pin order. Work in progress or awaiting a blocking decision stays in Running.
  A dot indicates a direct reply or agent notification, even while a turn is
  running. A question count remains until those questions are settled. The
  Unread *section* follows those three facts, not broad activity. The Unread
  *filter*, Mark all read and the app badge keep the broader completion count.
  Date groups use local calendar boundaries, with This week covering the five
  dates before yesterday. The relay still provides the legacy `section` field
  for older clients. See [attention receipts](ATTENTION.md) for target negotiation.

  A conversation is pinned with a long-press on its row or from the ☆/★ control
  in the session view's header; either way the row ends up under **★ Pinned**,
  out of the section it ranked into. Both write the **shared durable pin store**
  (`sidebar-pins.json` via `local_operator.tui.sidebar_pins`) — the same file
  the TUI's `F10` and the desktop app's pin action read and write — so a pin
  made on the phone appears on the other surfaces and vice versa. The route is
  `POST /api/sessions/{id}/pin` with `{"pinned": bool}` (desired state, not a
  toggle, so a retried request cannot flip the pin back). A pin made on another
  surface reaches an open phone list without a reload within one discovery
  pass (`SCAN_INTERVAL_S`, 2 s): that pass stats `sidebar-pins.json` once per
  tick and repaints the list only when the pinned set changed.

  The PRESS and the MOVE are two phases, and the split is what keeps the rows
  still. The press paints the ★ on the row at once — an optimistic mark
  (`store.pinMarks`), never a rewrite of the row — while the sections (★ Pinned
  among them) keep partitioning on the daemon's own `pinned` flag, so nothing
  reorders until a list frame from the daemon confirms the pin. A confirmed pin
  then moves the rows, by up to one row height (measured in the app at 62.90px
  ≈ 1.24 row heights including the first `★ Pinned` heading, and 76.50px when
  the confirming frame arrives from the terminal, with a +88.50px scroll
  adjustment) — the accepted cost of a lift, paid after the daemon has agreed,
  and movement at or below one row height is inside the envelope rather than a
  defect. A pin the daemon does not KEEP clears the mark and reorders nothing —
  a `409`, or a `200` whose body reports the state it read back instead of the
  one that was asked for; either way the row never moved, so there is nothing to
  put back. The session view's header reads the same mark, so the two surfaces
  agree about a ★ by construction.

  A pin needs the conversation's durable folder, so pinning a session in the
  moment before its first message lands on disk is refused with a 409 rather
  than stored as a pin the list cannot show. THIS RELEASE SHOWS NO REFUSAL
  TEXT — a refused pin is the ★ clearing again, and nothing names the reason;
  the daemon answers with the reason in the 409 body exactly as before, and the
  follow-up PR that rebuilds the refusal report is what puts it back on
  screen.
- **Session view** — transcript with TUI-parity rendering: user rows,
  assistant markdown, one-line tool calls with state glyphs and green/red
  diff counts, tap to expand/collapse args+output+diff; todos panel;
  subagents panel with tap-to-drill into a subagent's transcript and a
  back-to-parent crumb; approval/ask cards pinned above the composer.

  The view's FIRST FRAME IS THE FINAL LAYOUT: with no projection yet the screen
  paints the header row, the transcript's box and the composer's box (an inert
  `ComposerFrame` drawn from the composer's own class strings), so the
  projection's arrival is a content fill and not a full-layout swap. The
  composer is deliberately not live there — there is no session to send to and
  a control that silently drops a typed sentence is worse than a reserved box.

  **Fork point.** On the new branch only, the first visible user message written
  after the fork carries `fork_point: true` at the top level of its existing
  transcript entry. Render “Forked here” above that bubble only when
  `kind === "user" && fork_point === true`. This optional display hint travels
  with the same journal ID through live projections, deltas and history pages.
  It adds no message, prompt text or parent ID. A page that misses the row has
  no marker; neither a pinned opener nor a renamed conversation moves it.
  Older owners may omit the hint. Peers never infer it from the viewer's disk.

  Older history is paged in as the reader scrolls: the transcript asks for the
  rows below the oldest row it HOLDS, and the daemon answers from the JOURNAL,
  in journal order — the rows a compaction dropped included, which the fold's
  replay no longer reaches. That last part is the difference between "the phone
  shows a bounded tail window" and "the phone shows a bounded tail window of a
  conversation whose beginning it can never reach": with four compactions in
  one fixture journal, 639 of its 3,348 lines were reachable before and all of
  them are now.

  **One row is served once, at its journal position.** A cursor page never comes
  from the fold's render, because the render's order is not the journal's: it
  opens with the compaction marker and re-injects the latest compaction's
  `preserved_user_turns` UNDER THEIR ORIGINAL ROW IDS, and those same rows sit
  in the journal below the cut. Paging the render therefore served rows twice
  and, when a cursor landed on one of them, answered a page around the render's
  head plus a refill from the compaction boundary — rows the client already
  held, so `has_more` stayed true and the walk cycled. That is the ordinary
  shape rather than a corner: 60 of the 60 largest journals on the reference
  host carry preserved turns (median 13, max 446). The desktop has always
  answered this question from the journal, and the two surfaces agree row for
  row because both fold it with the same fold.

  Two consequences worth naming. A page is folded together with the NEWER rows
  that answer its own calls (a tool result's row is the call's row, so nothing
  extra is served), because the fold pairs a call with its result by looking the
  call up in what it has already walked — folded alone, the calls at a page's
  edge would paint `interrupted` however long ago they returned. And when the
  fold that produced the daemon's cached state did not read the journal from its
  first row (a bounded suffix read), the archive rebuilds the prune map from the
  journal before serving anything: a prune marker sits ABOVE the row it blanks,
  so a map covering only the fold's window would page the output the live fold
  had already hidden.
- **Composer** — the TUI composer, mobilized: multiline auto-growing field,
  model label + effort as tappable chips (opens the model sheet / effort
  rungs), typing `/` opens the slash-command sheet with fuzzy filtering and
  argument hints, send/steer/stop button morphing with turn state, resume
  affordance after an abort. A send paints the message as a PENDING ROW in the
  conversation immediately — before the daemon has acknowledged it — boxed like
  the row its op settles into (a prompt's bubble, a steer's quieter row) and
  reconciled against the session's own row by command id, so it resolves to
  exactly one row. The caption says what is actually true of it: `sending…`
  before the receipt, `queued — sends when this step finishes` (or `… with your
  next message`) for a steer the session is holding for a turn boundary, and
  `sent` once admitted. A failed send takes the row down and hands the text back
  to the field, and the retained-envelope retry beside it names the instruction
  it would resend — because the field is not where that text necessarily is any
  more.

When `capabilities.session_start.prewarm` is true, an authenticated client
can send `POST /api/sessions/warm` with `{}` while composing or dictating.
`200 {"ok":true}` acknowledges the hint, not readiness. No draft or session ID
travels with it. The relay can warm one interpreter for up to two idle minutes;
only a real start, resume or cold prompt can turn it into a session. Never wait
for the hint before sending. Without the flag or on failure, send as usual.

### Starting a chat as an agent or team (`GET /api/start-targets`)

`POST /api/sessions/start` accepts an optional, mutually exclusive `agent` or
`team` (a profile or team name). The relay validates it with the desktop's own
new-chat validator and writes the session's `attachment.json` before the child
spawns, so the first turn already runs as that agent, or as the team's manager
with the team brief and roster. The model is not taken from the target. The
picker's rows come from `GET /api/start-targets` (`agents`, `teams`, painted
`label`s, avatar hashes, and `degraded` when the registries cannot be read).

Both are licensed by `capabilities.session_start.agent` / `.team`. A client
MUST read them before offering a picker or sending a field: an older relay's
unkeyed start silently drops unknown fields, which would start an unbound chat.
Fields, refusal codes and idempotency rules:
[mobile-start-receipts.md](design/mobile-start-receipts.md).

### The armed index — wakes and monitors (`GET /api/schedules`)

The machine-wide read of what is ARMED: every conversation carrying wakes and
monitors, in one answer. It is index-backed like the asks aggregate and for
the same reason — a schedule outlives the runtime it was armed from, so this
answers with nothing running: one directory scan per store (`wakes/store.py`,
`monitors/store.py`), no session opened and no owner dialled. The two families
share one route because they share every surface they are drawn on (the TUI
paints both into its single wake band), so one fetch feeds the phone's
Schedules view.

The payload is `{"wakes": …, "monitors": …}`; each value is its desktop
listing's shape field for field (`GET /v1/desktop/wakes` / `…/monitors`):
`entries` per carrying conversation (`session_id`, `name`, `cwd`, `origin`,
`dormant`, `ghost`, `next_due_at`, and the rows beneath), plus `generated_at`,
`total`, `truncated` and the store's own `read_error` — an index that could
not be read is reported as such, never as "nothing is armed". The wake listing
also carries the `supervisor` block (whether anything would actually fire a
cold wake); the monitor listing deliberately has none — monitors never engage
a cold session, so a supervisor-shaped field would advertise a watcher that
does not exist.

The route is READ-ONLY. Arm, edit and cancel stay on the terminal and the
desktop plane until the phone's write half ships with its own review.

### The checkpoint manifest — one conversation's rail ticks (`GET /api/sessions/{id}/checkpoints`)

The transcript rail's ticks for one conversation: a tick for every user turn
and for every completed agent turn, each with its outcome and, on completions,
its naming state. The phone reads it because it cannot derive it from what it
holds: the phone's transcript is a bounded tail window (the window
`GET /api/sessions/{id}/history` back-fills), so a rail built from the frames a
phone happens to carry would silently mark only the tail of the conversation —
worse than no rail. The manifest is derived from the journal by
`session/transcript_index.py` — the desktop rail's own derivation — and served
in the desktop's own wire model (`session_id`, `index{state, built_at}`,
`checkpoints[]` of `{id, kind, turn, ts, seq, text, outcome, naming}`), so the
two surfaces cannot drift. It needs no runtime: a conversation nothing is
serving still has its journal.

`index.state` carries the honesty: `ready` (possibly with no ticks — a
conversation with nothing written yet), `building` (a scan is in flight and
`checkpoints` is the previous scan's; the client polls) or `error` (the last
refresh failed — a journal that fails to read after a successful stat must
never render as "no checkpoints"; the mobile suite pins the unreadable
(`chmod 000`) file → `error`). The bound is exactly that: a journal that
cannot be `stat`'ed at all still maps to `missing` → `ready` + `[]` in the
shared derivation — pre-existing, deferred: the fix changes the desktop rail's
and `find`'s semantics and ships separately (recorded on PR #2068).
`unsupported` cannot arise here: a conversation this relay cannot see locally
is a 404, not a state.

Read-only by design: the naming warm (`sessions.checkpoints.warm`) is a
desktop-plane spend and is not served on this route.

### The open frame (`open_frame: 1`) — the relay's seam

The desktop open frame (`docs/DESKTOP_API.md`, §"The open frame") is a page
counted in paintable rows, cut back to the oldest included run's opening user
row, with non-painted bytes stripped and per-run facts attached. **The phone
does not serve its first frame from it in this revision, and that is a
precondition rather than a preference.** The relay's first frame is the
PROJECTION, and `_durable_projection` folds todos, subagents and asks out of
rows the strip removes — a fold started from a stripped page would lose derived
state that no later read can restore, because `/api/sessions/{id}/history`
cannot bring back a row the fold never carried. The lane that bounds the fold
(`DurableFoldCache.load` folds from the newest compaction's `first_kept` or a
tail anchor instead of BOF) lands that precondition.

The seam is `local_operator/session/open_frame.py`: the strip, the row cut and
the facts join are a pure function of (rows, index facts, limits), with no HTTP
route and no desktop bridge in it, so `mobile/` can import it the day its fold
has a bounded suffix to start from. Nothing in this contract changes the
daemon's routes, the projection's shape or the web UI.

### Highlights (`supplements-v1`) — the relay's seam

Turn supplements ("Highlights") follow the open frame's shape: the owner runtime journals
a `supplement_v1` row after an eligible turn, and `supplement_progress` events ride the
job; both reach a viewer only under the two-half `supplements-v1` gate — the owner's
capability string ANDed with the viewer's own declaration. A relayed viewer declares
with `auth["supplements"] = true`; `supplements` is a name on `network/dial.AUTH_FIELDS`,
so the relay forwards it (the entry-times declaration once shipped inert for want of
exactly this line). A viewer that does not declare receives no event and no projected
row and paints no unknown kind; the row is journaled either way.

The phone renders it, under the same gate: `mobile/web`'s supplement frame (`supplement-block.tsx` + `supplement-frame.tsx`) paints the block — the file callouts, the `N more files` disclosure, the state line and its controls, and components in a sandboxed frame — and the projection's `supplement` arm and `durable.py`'s journal collection feed it the rows. Both relay routes are live: `gate()` authenticates the caller first, the document's digest is reference-checked against the session's journal, and a 404 means only a missing supplement or file. The one lane still pending is the phone app's own WebView frame (below), not the web surface.

Row and event shapes (newest version per anchor; the stale-row rule; the live-only
`running`/`cancelling` states): `docs/DESKTOP_API.md`, §"Turn supplements". Not in this
release: no image components (documents carry HTML only in v1), no mesh transfer (a
peer-held file is named but not previewed), the phone app's own WebView frame is
pending its own lane, and static preview URLs are not yet token-enforced (tokens are
minted and accepted, but a request without one is not refused).

### Team Bridge card bodies (`team_bridge_card_body`) — `GET /api/sessions/{id}/bridge-cards/{entry_id}/body`

An inbound Team Bridge delivery reaches the phone as a `notice` row with
`custom_type: "team_bridge_message"` (the live arm also sets
`details.custom_kind`) whose text is only the receipt line
(`<sender> · <conversation>`, `harness/bridge_copy.py`). The journal never holds
the body — it is replayed, forked, exported and compacted, and a body there could
be neither revoked nor kept out of the model's context. The admitted body lives in
core's display store and is read separately, keyed by that row:

- **Capability**: `capabilities.features.team_bridge_card_body >= 1` on the
  session-list frame (the same `server/features.py` flag `/v1/capabilities`
  carries). Absent, a client must not call the route and keeps today's receipt
  line unchanged.
- **Auth**: the cookie gate (`gate()`); `401` without it, like every relay route.
- **Scope**: only a durable user conversation on THIS machine (`404 {"error":
  "unknown session"}` otherwise, including a peer's remote row) and only an
  `entry_id` that names a `team_bridge_message` row in it (`404 {"error": "no such
  bridge card"}` otherwise) — never an arbitrary message id.
- **Response** (bare JSON, no envelope; `Cache-Control: private, no-store`):

  ```
  {v: 1,
   items: [{message_id, conversation_id,
            state: "admitted" | "pending" | "held" | "refused" | "not_admitted" | "unavailable",
            body?: str,              // admitted only; UNTRUSTED markdown
            source?: "local" | "hub",
            hold?: {class: "awaiting_review" | "transient", held_for_s},
            reason?: "signed_out" | "other_account" | "not_member" | "deleted" | "hub_unsupported" | "offline"}],
   more: int,                        // ≤20 items; a coalesced card's rest is counted here
   card?: {received_at?: str,        // ISO-8601 UTC ("2026-11-21T14:56:48.454293Z") of the card's journal row
           thread_reply: bool}}      // the card is a reply inside a thread
  ```

  `card` is additive within `v: 1` and describes the card ROW, not a body: it
  comes from the card's own journal row (no hub read), so it is present on every
  answer for a found card — local-only, held, pending and every `unavailable`
  reason alike — and absent only on the nothing-to-resolve answer below. The
  relay transcript row carries no timestamp and no thread marker, so this is
  where a client gets the time and thread-reply marker it shows beside the body.

- **States are the server's word.** `held` with `hold.class: "transient"` means
  screening has not run yet (not a moderation decision); any other class is
  "held for review" (a review hold can still be released or refused). `refused` comes only from the hub's rejection and carries
  no reason to show. `reason` qualifies `unavailable` (`deleted` = the message was
  deleted; `offline` = the computer could not reach Radient). A client maps an
  unknown state, an `admitted` item without a body, or a malformed frame to
  unavailable — never to a guessed outcome.
- **Not yet written.** A live receipt can reach the phone before its journal row
  is written (an idle or steered session emits the receipt, then persists under
  the turn lock), so the first read of the newest card can answer `404 {"error":
  "no such bridge card"}`. The phone web treats that one body (not every 404) as
  "not yet": it keeps Loading and re-asks after 0.5 s and 1.5 s, abandoning the
  waits on unmount, and shows the generic unavailable line only if the row is
  still missing. An empty `items` list with `more: 0` (a card from before
  receipts carried message ids) is "nothing to resolve": no panel, the receipt
  line alone, as in the TUI.
- **Re-read while on screen, never cache past it.** `pending`, `held` (either
  class) and `unavailable`/`offline` are NOT final: a pending body is handed off
  at the receiving session's next turn, measured (n=4005) at p50 45 s, p90
  21 min, p99 100 min, max 8 h. So a mounted card re-reads such an answer on a
  5 s, 10 s, 20 s, 30 s, then every-60 s backoff with no overall give-up,
  re-reads at once when the app becomes visible again, keeps the last answer on
  screen during a re-read (no flash back to Loading), and stops on a final
  answer, on a non-"not yet" 404, or on unmount (aborting the in-flight read).
  A failed read (network, 5xx, malformed frame) is asked again on the same
  backoff. Re-reading a pending/held item is a local read in core. A remount
  reads again; revocation (sign-out, leave, account switch, hub delete) shows
  on the next read. Policy module: `mobile/web/src/lib/bridge-card-reread.ts`
  (the TUI's twin is `tui/bridge_card_body.py`). Render the body as data under
  an "External message · untrusted content" frame.

Desktop twin and resolution order: `docs/DESKTOP_API.md` (`.../bridge-cards/{entry_id}/body`).
The web relay's card is `mobile/web/src/components/bridge-card-body.tsx` over
`lib/bridge-card-body.ts`.

### The peers' rows — other devices' sessions (`GET /api/sessions?include_peers`)

The relay half of "sessions and delegation": the sessions OTHER devices hold,
appended below the local rows. Verified against `origin/main` at
`924ccd3a7b7c` — before this the relay had no transfer route and no
`include_peers` anywhere in the package.

**How the relay reaches the mesh.** It does not hold peer links of its own.
The one process that speaks the mesh is this device's network relay
(`lop network`, `network/relay.py`), which publishes a `0600` record under
`run/peers/<pid>.json` and serves a loopback, key-authenticated control socket;
the daemon reaches the mesh through it exactly as the CLI and the desktop
plane do — the federated listing (`session/peer_rows.py`, the TTL-cached
projection the sidebar groups on) read through `mobile/mesh.py`. A machine in
no network opens no socket (the listing's own zero-relay short circuit, now
inherited by this route) and reads as "no peer rows", not an error.

Each remote row carries the desktop row's flat locality fields field for
field — `locality` (`"remote"`), `owner_device`, `owner_device_name`,
`reachable`, `unreachable_reason` (glossed, like the desktop's, so no client
keeps a glossary), and `placement`/`origin`/`last_synced_at` as nulls, because
the federated row carries no owner's stamp and a null is no claim — plus the
phone row's own fields where they answer (`session_id`, `section`, `pinned`,
`conversation_name`, `mtime`, `created_at`) and the transport's
`live_state`/`pending` pair verbatim. The nested transport `peer` block is
deliberately NOT published, and neither is a third spelling of the state:
`section` files a remote row into the ordinary bins through the shared
`catalog.entry_for` rule (`pending`/`live_state` is ACTIVE, else PREVIOUS) —
there is no separate remote section. An old-build peer's birth stamp can
arrive as a non-number; it reads as the no-claim zero and sorts last inside
its bin, never a crash and never special-cased.

The read is a loopback fan-out behind the listing's own TTL cache, run on a
worker thread. A relay that does not answer contributes no rows — the same
`peer_session_rows` contract every other surface reads — and the answer stays
a 200. The list's SSE stream takes the same flag
(`/api/sessions/events?include_peers=true`) so a phone's screen cannot flap
between the two answers on its next repaint; without the flag both answers are
byte-identical to what they were before.

### Remote conversations — owner-bound view, history, commands and media

A remote row opens through the **same** `/api/sessions/{id}/events`, `/history`,
`/command`, `/image` and `/attachment` routes as a local conversation. Opening is
not recall: the session and its runtime remain on their owner. Explicit transfer
remains a separate action. The phone supplies a session id, never a peer URL,
control key, attachment digest or filesystem path. The relay resolves the owner
through the same trusted mesh catalogue as the desktop and retains that
owner/session binding for each operation and upstream viewer.

Feature-detect this object on the authenticated capabilities payload:

```json
{"remote_sessions":{"available":true,"version":1,"view":true,"history":true,
"supported_command_ops":["prompt","steer"],"media":true,
"supported_media_kinds":["image","video","file"],"file_sources":["retained_document"],
"document_upload":false,"audio_upload":false,"skill_invocation":false,"supplements":true,
"supplement_kinds":["document","file","sound"]}}
```

`available` describes this relay's implemented baseline, **not** every peer's
build or grants. Owner reads separately negotiate `mobile-session-read-v1` on
the authenticated mesh link. An old peer is unsupported, not an empty chat.
Only `prompt` and `steer` are currently admitted remotely; model/slash/stop/ask
controls must not be enabled by this capability. Prompts/steers carry their
original `command_id` UUID and inline image bytes through existing owner
admission and staging. A retry retains that UUID; a missing acknowledgement is
ambiguous and must not cause automatic resubmission. Remote skill expansion,
audio and document **upload** are explicitly unsupported; the UI must not drop
these payloads or infer support from a local capability. Highlights (turn
supplements) are a separate contract, described below under "Remote Highlights";
`supplements:true` with `supplement_kinds` says this relay serves them.

Reading a stopped conversation does not engage a runtime. History is folded at
the owner using the mobile schema and the existing durable/journal reader,
including backward pagination across compactions and forward `after` cursors.
Desktop journal envelopes are never passed through as mobile transcript rows.
A live view uses `RemoteSessionClient` projections, with one upstream reader per
owner/session shared by active HTTP viewers. The final SSE release closes that
reader, including cancellation before headers or while sending a body. A cold
stream can observe a runtime subsequently started elsewhere without starting
one merely to read. `?have=` retains the existing projection seed contract.

Media references are row id plus family-specific index. Images use `/image`;
video uses `/attachment?kind=video`; retained input documents add sparse
`files:[{index,filename,mime_type,bytes}]` transcript refs and use
`/attachment?kind=file`. Files are downloads, not remote document-upload
support. No reference exposes an origin path, retained path or digest as byte
access authority. The owner resolves the exact user-session transcript block
(including tool-row ids), honors prune markers, then reads retained bytes. A
missing object is a media miss, never a request to read the original file path.

The mesh courier reuses the session-view-authorized history carrier with an
explicit `mobile_session_read` purpose (`history`, `journal_history`, `projection`,
`media`, `supplement`). Media requests carry only `entry_id,index,kind,offset,length,expected_media_id?` beside
the session. Coordinates are exact integers, not booleans; chunks reuse the
existing mesh sync chunk bound, and the actual encoded acknowledgement must fit
the existing history reply budget. Responses bind session, entry, index, kind,
content identity, MIME, total, offset and base64 bytes. Subsequent chunks must
match that identity; the HTTP relay validates every answer before yielding it.
Video bodies are streamed through bounded chunks, not buffered as whole videos.
The existing Range parser supplies full `200`, exact single-range `206`, and
unsatisfiable `416` with `Content-Range`; malformed/multipart ranges retain its
full-body fallback. Cancellation closes the request-owned local courier socket
and stops further chunk requests. An owner read already dispatched may finish
within the existing bounded mesh deadline; it owns no persistent media viewer.

Remote failures carry `{error:<code>,code:<code>,remote:true}`. Preserve loaded
content on these errors; SSE sends `remote_error` rather than replacing the
projection with an empty one.

| Status | Remote code | Meaning |
|---|---|---|
| 503 | `remote_owner_unresolved`, `remote_unreachable` | ownership or transport could not be established; retry without recall |
| 409 | `remote_unsupported` | owner build/operation does not implement this contract |
| 403 | `remote_forbidden` | the authenticated mesh member lacks this operation's grant |
| 404 | `remote_session_missing`, `remote_media_missing` | owner session or retained object is missing |
| 409 | `remote_cursor_missing` (`reset:true`) | discard the history cursor and reload |
| 409 | `remote_media_changed` | byte identity/coordinates changed; do not concatenate versions |
| 409 | `remote_command_ambiguous` | no reliable admission acknowledgement; retain the UUID |
| 409 | `remote_supplement_needs_running` | a Highlight file is cwd-relative and the owner has no live runtime; "Open on <owner>" |
| 413 | `remote_too_large` | the Highlight file is over the 10 MB preview cap (component over 1 MiB) |

A genuine phone authentication failure remains HTTP **401**. No peer permission,
old-build or offline result is translated into phone logout. A view grant does
not grant drive: the existing mesh authorizer checks every history/media read,
and every forwarded control frame independently.

#### Remote Highlights — component documents, featured files and sounds

A remote row's Highlights use the **same** URLs as a local conversation's:
`/api/sessions/{id}/supplements/{digest}/document`,
`/api/sessions/{id}/supplements/{job}/file?i=<index>` and
`/api/sessions/{id}/sound?digest=<digest>`. The projection already carries each
Highlight row from the owner; only the bytes cross the mesh, on request — nothing is
snapshotted at turn time, so a featured file is read as it is NOW on the owner,
exactly as the owner's own phone would read it.

- **Carrier.** `peer_session_history` with `mobile_session_read="supplement"` and only
  `kind` (`document|file|sound`), `ref` (a 12-hex job for `file`, else a 32-hex
  digest), `index` (0 for digest kinds), `offset`, `length`, `expected_media_id?`.
  Both peers validate the shape; 512 KiB chunks under the history reply budget; the
  answer binds session, ref, index, kind, sha256 identity, MIME and total, and later
  chunks must match that identity (a changed file is `remote_media_changed`).
- **Featured files are collected, then sent; sounds stream.** A featured file is
  capped at 10 MB, so the viewer fetches every chunk of the requested window
  (each still its own re-authorized, identity-checked frame) BEFORE it sends a
  header: a file rewritten or a grant revoked mid-transfer is a real `409
  remote_media_changed` / `403 remote_forbidden`, never a short `200`. A declared
  total over the cap is `413 remote_too_large` at the viewer too — it does not
  trust the owner's cap. Sounds (and retained media) have no cap and keep
  streaming: once their `200`/`206` is sent, a later refusal can only end the body
  early, so **a short read on a streamed body must be treated as
  `remote_media_changed`** — discard it, never concatenate a retry onto it.
- **Range differs by transport, not policy.** A remote featured file honours
  `Range` (`206`/`416`); a LOCAL conversation's featured-file route answers `200`
  with the whole body (pre-existing, unchanged here). Clients must accept either.
- **Capability.** `mobile-session-supplements-v1`, checked by the viewer before
  forwarding AND by the owner before serving. An owner without it is
  `409 remote_unsupported` ("Update <owner>").
- **Authorization.** Every chunk is its own mesh frame, so the view grant and the
  session/owner binding are re-checked per chunk (#4057's S1 rule): a grant revoked
  mid-download stops the next chunk with `403 remote_forbidden`.
- **Documents.** The owner checks a `supplement_v1` row references the digest and
  returns the raw component (capped at 1 MiB); the **viewer** assembles it with its
  own `assemble_stored_component`, so the CSP comes from the build serving the phone.
  Still JSON `{html}`, never `text/html`.
- **Sounds.** The owner checks the digest is in a row's `sounds[]` and the stored
  type is `audio/*`; Range is supported.
- **Featured files — the whole local policy (operator decision, 2026-11-15).** The
  owner runs `session/media.resolve_supplement_file`, the function its own phone route
  runs: the path the row recorded, resolved under the owner's cwd, `~` or the
  session's scratchpad, the §4.3 denylist, regular files only, the 10 MB cap and the
  suffix allowlist (never `.html`/`.svg`/`+xml`). cwd comes only from the **owner's
  own** live registry record — never from the viewer — and a cwd-relative path with no
  live owner runtime is `409 remote_supplement_needs_running`. **This means a view
  grant can now read files a Highlight names under the owner's cwd or home**, within
  the denylist and cap. That is wider than `network/files.py`'s pull scope (pad +
  referenced digests) and was chosen deliberately by the operator ("every file the
  Highlight names, with the same rules as on that computer"), because view grants go
  to the operator's own devices: opening a Highlight's file on the phone discloses
  what opening it on the computer does. The policy lives in one place
  (`resolve_supplement_file` and the scope note above it); narrowing it again is a
  change there.
- **The viewer never trusts the peer's MIME.** A file's type must be one of the local
  allowlist's own values (else `application/octet-stream`); a sound's must be
  `audio/*` (else 404). Responses carry `no-store`, `nosniff` and a sandbox CSP;
  non-image files add `Content-Disposition: attachment`.

#### Labeled image grids (`image_grid`) — placements, fallback and `/inline-image`

`image_grid` is an inline UI widget for comparing or scanning 2+ local raster
images together (before/after pairs, galleries, multi-step captures) inside an
assistant message marked with `source_version == 1`.

- **Payload.** `{"type":"image_grid","title":string,"columns":int,"images":[...]}`.
  `title` is non-blank and ≤256 UTF-16 units. `columns` is an integer 1–4 (default
  `2` when omitted; `bool`, floats and strings are refused). `images` has 1–16
  items of exactly `{src, label?}` (no other keys — a typo like `caption` fails
  closed). `src` is a local absolute `/...` (never `//`) or `~/...` path, stripped,
  ≤1024 UTF-16 units (checked after `.strip()`, with raw `U+FEFF` BOM rejected
  before stripping), with no `..` path segment and no `<`/`>` or Unicode category
  `C` (`Cc`/`Cf`/`Co`/`Cn`/`Cs`: control, format, private-use, unassigned or
  surrogate code points) characters, and `src` must have a case-insensitive
  raster suffix in `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp` (the Python
  producer enforces this allowlist; `.svg`, `.tiff`, `.heic`/`.heif`, `.avif`
  and extensionless paths are rejected, while phone-web's TS decoder
  intentionally omits the suffix check on the forged wire). Max file size is
  20 MiB (`INLINE_IMAGE_MAX_BYTES`). `label`, when present, is non-blank after
  stripping, ≤128 UTF-16 units, and free of C0/C1 and bidi override/isolate
  (`U+202A–U+202E`, `U+2066–U+2069`) controls; when omitted, viewers caption
  the tile with the filename basename.
  `src` is a local path only — never a URL or a cwd-relative path.
- **Write-time pinning (durable tiles).** At transcript-write time
  (`_message_entry` in `session/transcript.py`) every `image_grid` tile whose
  `src` the route would serve right now is copied into the content-addressed
  pinned store `<config_dir>/inline-images/<sha256[:32]>.<ext>` (0600 files in
  a 0700 directory, atomic publication, never deleted, outside
  `attachment_gc.py`'s `<config_dir>/attachments` root; `<ext>` is the lowercase
  written raster suffix from the grid allowlist). The stored fence
  (`inline_ui_source_blocks`) and the fallback Markdown `F` in the row's `text`
  are rewritten so `src`/`dest` point at the pinned path from then on; an item
  that had no `label` gains its trimmed **original basename** as `label` so the
  caption does not silently become the digest filename, while items that had a
  label keep it. Each tile is pinned independently: a tile whose source is
  refused or missing keeps its original `src` (a mixed grid may be partially
  pinned), and a fence whose per-block rewrite cannot reproduce the joined-text
  projection keeps every block unchanged. Pinned tiles are immutable and content-addressed: overwriting or
  deleting the original (including reclaiming the whole scratchpad) leaves the
  transcript's bytes intact, and re-pinning identical bytes is idempotent.
  Pinning is best-effort: if the store cannot be written, or a source is
  missing/refused, the message write still succeeds and each refused tile keeps
  its original `src`. Rows without an `image_grid` fence are byte-identical.
- **Placement `span` and `F` fallback.** The basis `text` (and the transcript row's
  `text`) is **byte-identical for every viewer** and always contains the Markdown
  fallback `F` (`**<title>**` followed by `![alt](dest)` lines, where `dest` is
  `src` without angle brackets when free of whitespace and `()<>`, else
  `urllib.parse.quote(src, safe="/:@.-_~+")` so CommonMark and phone Markdown
  both parse it) at the fence's position. A viewer that negotiated `inline-ui-image-grid-v1` alongside
  `inline-ui-v1` receives placements `{"offset":u,"payload":{...},"span":n}` in
  the `version:1` sidecar envelope (`inline_ui.messages[id]` on SSE/history
  carriers, `widgets` per message on per-row envelopes). `span` is the UTF-16
  length of the padded `F` block `"\n\n" + F + "\n\n"` at `offset` (the fallback
  Markdown plus its two leading and two trailing newlines, which isolate `F` as
  complete top-level Markdown blocks); a capable viewer renders the grid in
  place of the exact half-open range `[offset, offset + span)` and keeps all
  prose around it.
  Both ends of that range sit on line boundaries or string bounds. Older viewers
  (or rows whose overlay was rejected/dropped) simply render `F` in place from
  `text`; per-phone filtering never rewrites `text` or moves sibling widget
  offsets. An `image_grid` fence that fails validation produces **no**
  placements and is never silently deleted from `text`: it emits salvaged `F`
  Markdown from recoverable local `src` items (`/...` non-`//` or `~/...`, no
  `..` or control/bidi characters, any suffix allowed in fallback) with an
  optional `**title**` line, or preserves the literal fenced block verbatim
  when no safe local `src` item exists.
- **Per-phone opt-in (`inline_ui_image_grid=1`).** On
  `GET /api/sessions/{id}/events` (SSE) and `GET /api/sessions/{id}/history`,
  `inline_ui_image_grid=1` requests `image_grid` placements **and is honoured only
  when `inline_ui=1` is also present**. A request without both gets
  `image_grid` placements filtered out of the `inline_ui` envelope while
  non-grid placements (charts, tables, replies) stay intact at their offsets and
  `text` (envelope basis and row `text`) keeps `F`. Phones never have to parse
  `image_grid` unless they asked for both parameters.
- **`GET /api/sessions/{id}/inline-image?path=<url-encoded path>`.** Serves one
  local raster's bytes for an `image_grid` tile on a **local** conversation on
  this relay (a live local session or a durable local user session).
  - **Auth and query.** Requires the relay's session cookie (`gate`); anonymous
    calls get `401` JSON `{error:"authentication required"}`. `path` is
    percent-encoded **once** (e.g. `encodeURIComponent(src)` / `URLSearchParams`);
    the server uses Starlette's already-decoded query value directly and never
    unquotes a second time. Missing or empty `path` is `400` JSON
    `{error:"path required"}`. Peer-hosted mesh sessions (`remote_row`) are **not**
    proxied — a mesh-remote `path` fetch is an explicit non-goal and returns `404`.
  - **Path policy (`session/media.resolve_inline_image`).** Runs off the event
    loop. The written path must satisfy the `src` grammar above; after
    `expanduser` and `realpath` (symlinks resolved **before** root comparison), the
    resolved path must lie inside at least one allowed root: the session's live
    `cwd` (or its durable recorded cwd for an ended session), the user's home
    (`~`), the session's own scratchpad (`<session dir>/scratchpad`),
    `<config_dir>/inline-images`, `tempfile.gettempdir()`, `/tmp`, or
    `/var/tmp`. Both the written suffix and the
    resolved target suffix must be in the 9-entry raster suffix allowlist
    (`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`, `.heic`, `.heif`, `.avif` —
    **no `.svg`, `.html`, `+xml`, text or video**), and the `Content-Type` comes
    from that table alone. `supplements.denylist.is_sensitive_for_supplements`
    must allow the path (credential/config rules apply; only this session's own
    scratchpad root carve-out applies, never another session's). The one
    exception inside the config dir is the **pinned-store carve-out**, checked
    before the denylist: the resolver accepts a file only when the written
    leaf is not itself a symlink and its `realpath` sits directly in
    `<config_dir>/inline-images` (no subdirectory; a symlinked parent alias that
    resolves into the store is accepted because only the resolved path is
    judged), its filename matches
    `^[0-9a-f]{32}\.[a-z0-9]+$` with the suffix in `INLINE_IMAGE_TYPES`, it is a
    regular non-empty file within the 20 MiB cap, and
    `sha256(bytes).hexdigest()[:32]` equals the digest in the filename; such a
    file returns the normal `SessionMedia` success path. Wrong digest,
    non-digest name, subdirectory, symlink, or other suffix falls through to
    the existing policy and is refused (the denylist itself,
    `supplements/denylist.py`, is unchanged). The file must be an existing
    regular non-empty file of at most **20 MiB**.
  - **Response headers and status codes.** `200` returns the exact bytes with
    `Content-Type` from `INLINE_IMAGE_TYPES`, `ETag: "<sha256 hex>"` (the sha256 of
    the served bytes), `Cache-Control: private, no-cache` (always revalidate via
    ETag — an agent overwriting `after.png` must never be masked by a cached
    image), `X-Content-Type-Options: nosniff`, and
    `Content-Security-Policy: default-src 'none'; sandbox`. A matching
    `If-None-Match` (weak comparison, via `_weak_etag_matches`) returns `304` with
    an empty body and the same headers. Error statuses are JSON: `400` (missing
    or empty `path`), `401` (unauthenticated), `404` (`{error:"image not found"}`
    for unknown/peer-remote session, outside-roots path, denylisted path, bad
    suffix, non-regular/missing/zero-byte file), and `413` (`{error:"image too
    large"}` for a file over 20 MiB).

### Delta resume — forward history and skip-unchanged seeds

A phone returning from the background already holds a cached copy of the list
and of the conversation it was viewing. Two additive contracts let it fetch only
what moved instead of the whole seed (up to ~700 KB for a long session) plus a
backward heal. Both are RELAY capabilities on the list frame, so a client
feature-detects them and never probes: an older relay **ignores** both
parameters (it answers `?after=` with the newest page and `?have=` with the full
seed), which is indistinguishable from success without the flag.

| Capability | Contract |
|---|---|
| `capabilities.history_after = {"available": true}` | forward history cursor |
| `capabilities.seed_digest = {"available": true}` | `?have=` seed elision on both SSE streams |

**Forward history — `GET /api/sessions/{id}/history?after=<row id>&limit=`.**
Answers `{entries, has_more}` with the rows strictly NEWER than `after`, oldest
first, at most `limit` (the route's existing 1–200 bound, default 80). Page on
with the last returned row's id while `has_more` is true. The cursor row itself
is not re-served: its newer state (a tool call that finished) arrives on the
live projection the client opens alongside. `after` at the newest row is a
valid **empty** page (`200 {"entries": [], "has_more": false}`) — the client is
current.

A cursor the relay cannot continue from answers **`409 {"error", "reset":
true, "reason"}`**, never an empty 200 (a forward reader would read an empty 200
as "already current" and silently lose rows). The client drops its cursor and
takes a full (cursor-less) read. Reasons: the id is not in the conversation's
render (never this conversation's, a replaced journal, a reasoning row the
journal never holds), the id is a row the newest compaction re-injected at the
render's head (its marker, a preserved user turn, the carried tier — journal
rows from below the cut, so "the rows after it" would include older rows), or
the transcript is missing or failed to fold. A transcript this build cannot
decode keeps the existing `200 {"entries": [], "unavailable": …}`. `before` and
`after` together are a `400`. Requests without `after` or `journal` keep the
legacy behavior.

**Retained journal tail — `GET /api/sessions/{id}/history?journal=1&limit=`.**
Start at the latest retained journal row, not the clipped replay used by SSE
and ordinary opens. For a successful page require `journal_v1: true` alongside
`entries` and `has_more`. Entries are chronological within the page, including
compaction markers at their stored positions. Page backward with `journal=1`
and `before=<first entry id>` while `has_more` is true. The cut is exclusive;
local row groups can exceed the requested limit to avoid splitting a tool
message or a certified peer disclosure. The remote reply budget may shorten a
page without skipping rows.

`journal=1` cannot be combined with `after` (400). A cursor that no longer names
such a row gives a 409 with `reset: true`. An unreadable journal or a cut
whose dependencies cannot be verified carries `unavailable` and no proof; a
missing session retains the normal refusal. Archives are read through a
verified decompression cache, never restored by this endpoint. A current
writer witness avoids scanning the journal to find prunes; older or externally
changed journals and missing dependency metadata can still require a scan.
Older relays may ignore `journal`; a render-only reply is not authoritative.
On the mesh the bound owner must affirm `journal_v1: true`; an unsupported
owner gives `409 remote_unsupported`. No journal tail read is added to warm opens.

**Seed elision — `?have=<digest>` on `GET /api/sessions/{id}/events` and
`GET /api/sessions/events`.** A query parameter, not `If-None-Match`, because
header pass-through on an SSE request through the gateway and every React
Native fetch path is unverified.

- **Absent:** the stream is byte-identical to a relay without the feature.
- **Present (any value, including empty — the opt-in with nothing cached):**
  every `projection`/`sessions` frame on that connection carries `digest`.
- **Equal to the current digest:** the FIRST event is `event: unchanged` with
  `{"digest"}` (list) or `{"digest", "version", "activity_started_s"}`
  (session) instead of the full snapshot. The client keeps its hydrated copy as
  authoritative for the connection, patching the session's clock fields onto
  it; later repaints arrive as ordinary stamped frames.

The digest is the first 32 hex characters (128 bits) of sha256 over the frame's
canonical JSON (sorted keys, `,`/`:` separators) — the CAPPED frame the phone
actually receives, without `digest` itself. The session frame's clock fields
(`version`, which bumps every repaint, and `activity_started_s`, an age
re-dated at every serialization) are excluded, which is why the session's
`unchanged` event carries their current values. A digest that does not match
for any reason (including a field that moves with time) costs only the full
seed the legacy path always sent; it can never elide a changed frame.

### Steer journal order — `?steer_journal_order=1`

| Capability | Contract |
|---|---|
| `capabilities.steer_journal_order = {"available": true}` | delivered phone steers sit at their journal slot on the session stream |

A phone steer is painted on the live projection at SEND time and upgraded in
place when the drain delivers it at a later tool boundary. The journal — so
`/history`, a fresh mount and a resume — records it at DELIVERY. Without this
capability the live frame reads `steer, tool, tool` while every page reads
`tool, tool, user`: the "messages load out of order" report.

`GET /api/sessions/{id}/events?steer_journal_order=1` declares the fix for that
connection (only the exact value `1`; the parameter is per stream, like
`?have=`). On a declaring stream, once a steer is delivered its row moves to
just after the row it follows in the journal and its `kind` becomes `user` —
the page's kind, since the journal carries no steer marker. Its `id` does not
change, so a client keyed by id repaints the row instead of adding one. An
undelivered steer stays where it was painted (`kind: "steer"`), and a steer
whose anchor row is outside the capped frame keeps its slot (only the kind
changes). Several steers drained at one boundary keep their send order.

A stream that does not declare it is byte-identical to a relay without the
feature: send-time slot, `kind: "steer"`. That is deliberate:
local-operator-mobile builds before #359 mis-place a held row that moves later,
and installed phones never update in step with the relay. The ordering hint
(`steer_journal_order` on the projection, written by the runtime's fold) is
relay-internal and stripped from every SSE frame. An older relay ignores the
parameter, so a client feature-detects the capability rather than assuming the
order.

| Client | Declares | Sees after delivery |
|---|---|---|
| Phone app before #359 | no | send-time slot, `steer` (unchanged) |
| Phone app that declares it | yes | journal slot, `user` — matches `/history` |
| Relay web SPA | yes | held tab: the row keeps its held slot and repaints (upsert by id); fresh mount: journal order |

### Incremental deltas, compact tails, and lazy tool details

| Capability | Contract |
|---|---|
| `capabilities.projection_delta = {"available": true, "version": 1}` | `?delta=1` emits `event: projection_delta` (`trim_head` / `append_text` / `upsert` / `meta` / `remove_meta`) on `GET /api/sessions/{id}/events` |
| `capabilities.lazy_tool_details = {"available": true, "version": 1}` | `?tail=<N>` (clamped `20..80`), `?details=lazy` on `GET /api/sessions/{id}/events` and `GET /api/sessions/{id}/history` (stamps `details_lazy: true`), and `GET /api/sessions/{id}/entries/{entry_id}/details` |
| `capabilities.list_delta = {"available": true, "version": 1}` | `?delta=1` emits `event: sessions_delta` (`base_digest`, `digest`, `upsert`, `remove`, optional `order`/`fields`/`remove_fields`) on `GET /api/sessions/events` |
| `capabilities.interaction_receipt = {"available": true, "version": 2, "surfaces": ["relay-web", "native"]}` | `POST /api/interactions/receipt` records a relay client's bounded click/routed/parsed/painted stamps as `op:"receipt"` rows in `desktop-interactions.log`. The `surface` is derived by the route, never the body: `relay-web` for the cookie-only browser path, `native` only when the request also proves device custody (`X-Lop-Device` + `X-Lop-Device-Key`, verified against the device registry); a claim without a verifiable pair is `403 device_identity_unverified`. Clients gate on their own surface in `surfaces` (web: `available`), so an older relay that omits the key receives nothing. |

All three are additive and opt-in per stream; clients that omit the query
parameters receive legacy full snapshots. Both delta streams fall back to full
`projection` / `sessions` frames whenever a delta reaches 75% of full size or a
transcript reorders/shrinks. Authenticated JSON reads also emit Weak ETags
(`W/"..."`) with `304 Not Modified` and gzip compression (`Vary: Accept-Encoding`),
while `text/event-stream` SSE responses are strictly exempt from compression.

`?details=lazy` strips a settled tool row's expand payload — `output`, `diff`,
`partial`, and `args` the collapsed row does not render — and stamps
`details_lazy: true`; the full payload stays one `GET
/api/sessions/{id}/entries/{entry_id}/details` away. `GET
/api/sessions/{id}/history` (and `/history?before=` journal pages below a
compaction, through the same reducer and details route) accepts the same
`?details=lazy`, so scrolling up no longer pays a 5–55 KB tool-detail page. A row whose details the
transcript renders without a tap is never stripped: `ask`, the media generators,
`places`, and `todo`, whose inline cards on the relay web and the phone replay
the turn's phases from `details.args`. A bulky `jobs` or `bridge` row keeps
`args.op` alone (the condensed copy's noun splits on it). `?tail=<N>` slices the
transcript to its newest `N` rows (setting `transcript_has_older: true` and
dropping `transcript_head_pinned`) before the lazy pass, so a `tail` +
`details=lazy` + `have=` stream digests exactly the compact frame it would
receive.

That sliced seed is a **contiguous tail**: `transcript_has_older: true` with no
`transcript_head_pinned` means the oldest row on screen is the chronological
neighbour of the page behind it, so the relay web's transcript opens on it
without a history request — no mount fetch and no head-completion auto-fill. The
rows behind the seed arrive from `GET /api/sessions/{id}/history` on the reader's
first scroll toward the top or a tap on the top slot, the same gesture that pages
any transcript. Only a *pinned* head (the opener held above a disjoint tail) is a
hole the seed cannot show, and that is the one case that still fills its middle
without a gesture. A relay-web conversation switch is therefore one request —
the compact seed — with a `/entries/{entry_id}/details` read only when the reader
expands a stripped tool row.

### Signed ask answers — `ask_answer_proof`

A phone answer to a queued ask is recorded as `remote`, which never authorises a
dangerous delete, unless the paired phone signs it. A valid signature records
`answered_by: {"surface": "phone", "proof": "device-signature"}`, which the delete
guard and profile changes accept and private Hub writes do not (those need someone at
the computer). The key is the one the phone paired with; signing raises no prompt.

**A proof decides the label and never delivery.** A missing, bad, expired, replayed or
revoked proof still answers the ask. The relay's 403 for a revoked or unconfirmed phone
(`operator_device_revoked`, `operator_device_unconfirmed`) does not apply to `ask_respond`, `ask_revise` or
`ask_decline`: the proof is dropped and the answer is forwarded.

1. **Can this relay do it?** `capabilities.ask_answer_proof = {"available": true,
   "version": 1}`. The runtime's own capability string is `ask-proof-v1`.
2. **Would it count here?** The session projection carries
   `ask_proof: {"counts": bool, "reason": string}` whenever it carries asks, for a running
   or a stopped session. Show it before the person sends. Absent with asks present means
   the session's runtime predates this. `GET /api/asks` rows also carry `ask_proof`
   (`{"counts": bool, "reason": string}`), computed once per request from this computer's
   current operator anchor. It is additive, and reading it wakes or dials no runtime and
   mints no challenge, so a cross-session ask sheet gets a per-row forecast without
   opening projection streams. Older daemons omit it on `/api/asks` rows: read an omitted
   block as unknown (`runtime_unsupported` when no matching session projection `ask_proof`
   block is available either), never as `counts: true`. **It is a forecast about the
   computer; the reply is what happened.** `counts: true` can still be followed by
   `counted: false`: a phone that was revoked is not described by it, a running session
   keeps trusting the operator key it started with after a new one is installed (so a
   running row's aggregate `ask_proof`, read from the anchor installed now, can differ
   from its session projection's), and a projection block is only refreshed with the next
   projection.
3. **Get a challenge.** `POST /api/sessions/{id}/operator/challenge` with
   `{"action": "answer", "request_id": "<ask_id>"}` answers `{"challenge", "expires_s": 30}`.
   It is single use and bound to that ask. **A stopped session is woken first**, so allow
   30 s for this call; the challenge's own 30 s start after the wake. Concurrent calls
   share one wake. A slow computer can need longer than one call: the wake carries on (up
   to 3 minutes), so repeat the call while it answers `retryable: true`. If you stop
   waiting, send the answer unsigned: it is delivered as it always was.
   - `409` `ask_not_answerable`: a stopped session's ask that would not take an answer
     (answered, declined, dismissed, withdrawn, expired or unknown). Nothing was started.
   - `503` `session_not_running` with `retryable`: the wake failed. `true` means it was
     late or dropped; asking again joins a wake still in progress.
4. **Send.** The ordinary command body (`op`, `ask_id`, `answers`, `images`) plus
   `operator_sig` (DER ECDSA P-256/SHA-256, hex), `operator_key_id` and
   `operator_cert`, exactly as a signed tool approval carries them. Keep the whole body
   under 1 MB when it has images: past that the relay re-encodes them to fit, and the
   signature no longer matches the bytes.
5. **Read the result.** The reply adds
   `answer_proof: {"counted": bool, "surface": string, "reason": string}`. `surface` is
   the label on the record after this write (empty when the runtime did not name one).

**A late answer can be signed.** A timed-out ask takes an answer until it expires, seven
days after its deadline, and a signed one is stored with status `late` and surface
`phone`, which the guard accepts like any other answer.

**An unsigned answer cannot be signed afterwards.** The record keeps the weakest of all
its writes, so a signed `ask_revise` after an unsigned answer replies `counted: false`,
`other_write_unproven`. An unsigned revision of a signed answer removes the consent.

| `reason` | Where | Meaning |
|---|---|---|
| `ok` | both | It counts, or it counted |
| `no_operator_key` | both | This computer has no trusted operator key |
| `operator_key_file_only` | both | The operator key is a readable file, so any local process could certify a phone |
| `session_not_running` | challenge | The session was stopped and could not be woken |
| `session_on_other_device` | projection | Another device owns the session; no proof crosses the mesh |
| `runtime_unsupported` | reply | The session's runtime predates this |
| `unsigned` | reply | No signature came with the answer |
| `malformed` | reply | A proof field, or an answer or image it covers, is not a readable shape |
| `challenge_missing`, `challenge_expired` | reply | Never minted on this connection, already spent, older than 30 s, or minted by a runtime that has since stopped |
| `device_refused` | reply | The certificate is missing, forged, expired, revoked or not admitted, or this session still trusts the previous operator key |
| `ask_unknown` | reply | The runtime's store has no such ask |
| `signature_mismatch` | reply | The signature does not cover this question, answer and challenge |
| `other_write_unproven` | reply | This write was proved, and another write to the same ask was not |

**The signed bytes.** `lp(s)` is a 4-byte big-endian byte length, then the UTF-8 bytes.
`H(fields)` is the lowercase hex SHA-256 of every field's `lp`, concatenated. Strings
are used exactly as received: no trimming, no Unicode normalisation.

    message   = "lop-ask-answer-v1\0" + lp(session_id) + lp(ask_id) + lp(act)
                + lp(questions) + lp(answers) + lp(images) + lp(challenge)
    act       = "respond" | "revise" | "decline"
    questions = H("lop-ask-questions-v1", count, then for each question:
                  id, question, command or "", multi "1"/"0", secret "1"/"0",
                  persist "1"/"0", recommended index or "",
                  recommended_all count, then each index,
                  option count, then for each option: label, description or "")
    answers   = H("lop-ask-answers-v1", count, then for each question in the ask's order:
                  id, value count, then each value)
    images    = H("lop-ask-images-v1", count, then for each image in the order sent:
                  question_id, mime_type, hex SHA-256 of the decoded bytes)

Counts and indexes are decimal strings. A skipped question is present with no values. A
decline signs zero answers and zero images. The runtime rebuilds `questions` from its
own store, so a changed question never verifies.

**Sign the row you received, not the part your card draws.** The digest covers every
field a phone card can draw on either renderer. The native app draws `persist` but not
`command` or `recommended_all`; the relay's page draws all three. A field that is absent
signs as its default (`""`, `"0"`, or a count of `0`). `command_target`,
`human_required`, `question_id`, `bridge` and `site` are on the row, drawn by no phone
card, and not signed.

Golden vectors for all of this: `tests/fixtures/ask_answer_proof_vectors.json`.

### The transfer verb — a conversation's move (`POST /api/sessions/{id}/transfer`)

The write half, and the relay's half of
`POST /v1/desktop/sessions/{session_id}/transfer`: body `{to, keep?, wait_s?,
request_id?}` (`to` a device id or `"local"`), receipt `{phases[], locality,
owner_device, source_retired, session_id, new_session_id, mode, replayed}`.
The move itself runs through this device's network relay —
`mobility.request_move`, the CLI's own entry point, so the phone and a
terminal cannot disagree about what a move is. The phone plane's error
vocabulary wins where the two differ: a refusal carries the move's own
sentence in `error` and its machine `code` beside it, passed through
un-smoothed. A move refusal this device could not get an answer about is a
503, never a 409 that reads as "nothing changed"; a control reply the build
cannot read (`frame_unreadable` / `frame_too_large`) is a 409 with the relay's
sentence verbatim — the desktop route's own mapping for the same raises.

The request is long-held BY DESIGN — the move is a retirement, a copy and a
confirmation, and the only bound is `mobility.request_move`'s own per-shape
client deadline; `wait_s` accepts 0..300 seconds, refused by name outside
that. It runs on a worker thread, so the phone's stream and the other
sessions are not parked behind it.

`request_id` is the at-most-once key. A replay returns the recorded receipt
with `replayed: true` and dials nothing; a same-id retry that arrives
mid-move waits on the journal's per-key lock and then replays; a same id with
different input is a 409. An unconfirmed refusal (the request may be in
flight, or was never answered) and a control reply the build cannot read
(`frame_unreadable` / `frame_too_large` — the relay answered, so whether the
move ran is unknown) are RECORDED, so a retry replays them rather than
re-arming a move nobody can call settled; every other refusal left nothing
behind and releases the id, so a user who frees the session up and presses
again is not answered from a refusal forever. The journal is one small bounded
JSON file under the config root (`mobile-transfer-receipts.json`); an
unreadable journal refuses with a named 503 rather than resetting, because a
reset would silently re-open every recorded id.

### Assistant Markdown checklists

An authenticated **GET or PUT `/api/sessions/{id}/checklist`** addresses the
conversation's local owner, including saved conversations. The desktop peer
is `/v1/desktop/sessions/{id}/checklist` (same body, response in `result`).
Neither route wakes a runtime, edits Markdown/model history or starts a turn.
The TUI uses the same store directly: click the item, or use **Alt+L** for the
latest checklist, **↑/↓** to move, **Space/Enter** to check or uncheck and
**Tab** to return to the composer. This is separate from the todo tool.

* GET returns `{revision, items: {<message_id>: {<index>: {source, checked,
  revision}}}}`. Missing or `checked: null` means the original `[ ]`, `[x]`
  or `[X]` state. A cleared override retains its revision to reject late retries.
* PUT takes `{message_id, index, source, checked, expected_revision}`. Send the
  **desired boolean**, not a toggle; use the item's own last revision (0 if
  absent). A repeat is a no-op; a stale edit or source returns 409 carrying
  additive fields `reason` (`"index" | "source" | "revision"`), `source` (the
  final persisted marker stamp, or `null` for `reason: "index"`), and `revision`
  (the current item revision). Older clients ignoring those fields still see
  the same status and `error`/`code` (`checklist_conflict`). Success returns
  the complete GET shape. Missing messages (journal row not persisted yet)
  and non-assistant rows return 404 (`unknown_message`); malformed input
  returns 422. Older hosts without the route keep the authored state read-only.
  No peer row is saved on a viewing device.
* Use the durable **assistant entry id**, not a label or turn id. `index` is
  zero-based across all physical marker candidates in the message's projected
  Markdown, before splitting around widgets. Include examples in this count
  so differing renderers cannot silently retarget a click; only actual list
  items are mutable. See `session/checklist.py` for the grammar. `source` is
  the lowercase eight-hex FNV-1a stamp of the candidate lines (outer spaces
  and tabs removed, LF appended to each, UTF-16LE bytes without BOM). It
  guards against stale projections, not access. Neither labels nor message
  text are stored in the sidecar.
* Visible lists refresh independently of transcript SSE: a checklist-only
  write does not change that feed. Clients ignore older snapshots, retain
  local pending choices during a write, and reconcile on failure.

On mobile web, task items render as interactive checkboxes live during
streaming (keyed locally by durable message id and candidate index, not the
churning source stamp). Journal rows are append-only once written after
`MessageEndEvent`, so once a message id is in the journal its marker stamp
is final forever. Unflushed live toggles persist durably to the same sidecar
while optimistic checked state stays on screen: 404 `unknown_message`
retries with gentle capped backoff (never dropping local checks), a 409 with
`reason: "source"` retries immediately with the returned final stamp and
unchanged `expected_revision`, `reason: "index"` drops a vanished candidate
quietly, and `reason: "revision"` reconciles to server state. Unflushed
desired booleans are also cached in browser `localStorage` (`{message_id:
index -> {checked, at}}` — booleans and timestamps only, never labels or
answer text, 24h expiry, 500-item cap) so an unflushed tap survives reload
and flushes once the message is durable. Frame-cap-truncated prefixes
(`text_complete: false`) keep withheld `messageId` and render non-persisted,
read-only text without toggles.

### Conversation tags — central registry, rendered on the phone

Tags are a CROSS-SURFACE contract, not a phone feature: the categories and the
per-conversation assignment live in `local_operator/session/session_tags.py`,
beside the desktop app, the TUI and agent callers (including auto-tagging), and
this relay is one more reader of that store. Three additive pieces:

* **Every local row carries `tags: [{id, name}]` and `primary: id | null` —
  always present, on `GET /api/sessions`, on the `sessions` SSE frame and on
  `GET /api/sessions/past` and `/api/sessions/search`.** Untagged is `[]` and
  `null`; a client never needs a presence check to tell "no tags" from "this
  relay is too old to send them". Assignment order is preserved (it is the
  store's record, and the primary fallback), names come from ONE registry
  snapshot per listing, and unknown/deleted category ids are pruned on read —
  a deleted category never surfaces as an error.
* **`GET /api/tags`** → `{tags: [{id, name, order, conversations}]}`, read only.
  `conversations` is the store's own count of distinct EXISTING session
  directories (archived/hidden included, deleted excluded). There is
  deliberately no `PUT /api/tags`: identity (create/rename) stays where it
  already lives — desktop and agent callers — because a second implementation
  of category identity is how the two surfaces start disagreeing.
* **`PUT /api/sessions/{id}/tags`**, body `{tags: [ids], primary: id | null}`
  → `{session_id, tags: [{id, name}], primary}`. Desired state, applied
  atomically: empty list plus `null` clears, and a retried request lands on
  the same state. Exactly those two keys are required: a body without
  `primary` (or with an unknown/extra key) is 422, never a silent re-primary.
  Refusals are the desktop route's: 422 with the store's own
  sentence (unknown id, duplicate ids, more than 8, primary outside `tags`)
  and no file change; 404 `{"error": "unknown session"}` for an unknown,
  badly shaped or REMOTE id, and for a live entry with no durable
  `sessions/<id>/` directory (the desktop route's own rule — the tag store
  prunes no orphans, so admitting one would store an assignment no surface
  lists). Auth and the same-origin mutation gate are the pin route's. On
  success the route invalidates the summaries cache and wakes the list
  stream, so the writer sees the canonical read-back immediately and every
  other client repaints.

Remote/mesh rows (`?include_peers`) carry `tags: []` and `primary: null`
explicitly: their assignment lives in the other device's store, and this relay
has no local directory to write, hence a remote id earns the 404 rather than
a special flag.

The phone learns the routes exist from `capabilities.session_tags =
{"available": true}` on the list frame — a RELAY capability, like `i18n`, and
deliberately not `features.session_tags`, which is core's build fact and is
`1` on released relays that have none of these routes (so it cannot gate a
client). An older relay omits the key; absence means "no controls".

Writes from the desktop, the TUI, an agent or auto-tagging reach an open phone
within one scan tick (~2 s) without the tick walking the assignment directory:
`session_tags` publishes an additive equality marker (`tags/revision`, bumped
only by a REAL mutation — an identical re-write does not move it), and the
scan pass reads that one small file, rebuilding the projection and waking the
list only when it moved. The marker also carries cheap stats of the two write
sites, compared even when the token exists: an older-build writer that
replaces an assignment without bumping the token is still detected, and a
no-op write moves neither the token nor the stats. No path scans on an
unchanged tick. A read that repaints the list does not consume the change for
other clients: the wake compares against what the daemon last published, not
the list's own cache token.

## Notifications inbox (`GET/PATCH /api/notifications`)

The relay is a THIN ADAPTER over the same module the desktop routes call
(`local_operator/notifications/items.py`), never a second description of the
store: paging (`cursor`, the frozen `through_seq` boundary), the `observed`
id/revision tokens a bulk write must echo, and the
`waiting_count`/`waiting_unread_count` split are the desktop's own answers.

- `GET /api/notifications` — the reel. Same query parameters and the same
  payload as `GET /v1/desktop/notifications`, plus per-row `runtime_live` (this
  relay can reach the conversation now) and `durable` (its transcript survives a
  restart) — the two flags `GET /api/asks` established, so a row is never
  presented as answerable when it is not.
- `[redacted]/{id}` — one item, its context and its asks, carrying the SAME
  per-row `runtime_live`/`durable` pair as the reel with the same meaning. The
  detail answered `false`/`false` for every item until QA Q4, because it read a
  top-level `session_id` the item does not have — an item holds a nested
  `session` block — so both routes now share one reader.
- `PATCH /api/notifications` — `read`/`unread`/`dismiss`/`undismiss` over
  `ids[{id, revision}]`, or `session_id`+`through_seq`, or `all`+`through_seq`;
  every bulk target also needs the `observed` tokens, at most 500 per batch. A
  missing observation is `422`, never a legacy sweep.
- `POST /api/notifications/seen` — the PHONE's in-view receipt (decision D11,
  which supersedes round 1's blanket refusal). The body is
  `{items:[{id, revision, anchor_id, visible_since_ms?}], evidence:{surface,
  session_id, input_kind, input_at_ms, visible_since_ms}}` with `surface` pinned
  to `"native"` and `input_kind` one of `touch`, `press` or `scroll`.
  - The EVIDENCE is re-checked by the same store call the desktop uses: the row
    belongs to `evidence.session_id`, names its current `revision` and
    `anchor_id`, its own `visible_since` (or the batch fallback) sits between
    that row's `updated_at` and the input edge, the edge is fresh (≤120 s) and at
    least the dwell old, and a row already read answers `already`. Anything else
    is `skipped` with its reason (`unknown`, `stale_revision`, `anchor_mismatch`,
    `stale_evidence`, `already`), never a 500 and never a silent sweep.
  - An accepted row records `read_via: "in_view"` with `read_surface: "native"`,
    so provenance names the surface that produced it.
  - ANY other surface — including the desktop's own `"desktop"`, and an absent
    one — is refused `422 {code: "relay_surface_mismatch"}`. That is round 1's
    R6 negative, kept: this door serves the phone and nothing else.
  - Native keys on `capabilities.features.notifications_seen` (core's feature
    registry) and turns its receipt feed on only when it is present.

Every query the resource takes is validated by the DESKTOP route's own model
(`NotificationsQuery`) and every PATCH body by `NotificationsPatch`, so a bound
the app refuses is refused here with the same status. A store that cannot be read
answers `500 {code: "store_unavailable", error}`, the desktop route's own code
and sentence, never a bare "Internal Server Error".

Every route carries the cookie gate and answers `401` without it. The badge rides
the existing list stream: `notifications: {unread_count, waiting_unread_count,
waiting_count, high_water}` is a SIBLING of `unread` on `/api/sessions` and on
`/api/sessions/events`, and its key is ABSENT (never zeroed) when this relay has
no inbox or the store cannot be read. One fingerprint per scan tick over
`notifications.db` and its `-wal` wakes that stream, so a write from any process
reaches the phone within one scan interval without a second timer.

## Voice Lock profiles (`GET /api/voice-profiles`, `POST /api/voice-profiles/{id}/samples`)

Mobile dictation (`POST /api/transcribe`) runs against the operator's Radient Voice Lock profile (`stt.voice_lock.*`), but phone microphones have different acoustic signatures than desktop microphones. The relay advertises `capabilities.voice_profiles = 1` on the list frame and exposes two thin, personal-OAuth-only routes so mobile clients can inspect enrollment status and add phone-microphone calibration samples:

- **`GET /api/voice-profiles`** → `{profiles, voice_lock: {mode, profile_id, sensitivity}, max_samples_per_profile}`. Strictly person-scoped (uses `resolve_radient_oauth_access`; org API keys and signed-out sessions return `403 {code: "personal_auth_required"}`, and non-canonical hubs without opt-in return `400 {code: "personal_auth_required"}`).
- **`POST /api/voice-profiles/{profile_id}/samples`** → `{profile}`. Validates `profile_id` against `^[A-Za-z0-9_-]{1,128}$` (`400 invalid_profile_id`), parses one multipart audio part (`audio` or `file`) strictly in bounded RAM up to 10 MiB (`413 payload_too_large`, zero `/tmp` rollover per RFC §5.2 B4), validates the normalized MIME type against `STT_MIME_ALLOWLIST` (`422 unsupported_media_type`), and forwards to Radient with personal OAuth. Upstream Radient `APIError`s preserve passthrough statuses and promote enrollment quality reasons (`enrollment_too_short`, `enrollment_low_snr`, `enrollment_clipped`, `enrollment_multi_speaker_detected`, `sample_limit_reached`, `voice_profile_not_found`, `personal_auth_required`, `isolation_unavailable`) into `{error, code}`.

## Failure modes and rules

- **Daemon down, TUI up**: the TUI is unaffected; the record sits unpublished
  until the daemon returns and adopts it. Registration retries are cheap
  (one dial attempt per scan tick, backoff on refused).
- **TUI dies**: pid check + heartbeat reap it within one scan; the phone card
  flips to *ended*, offering resume.
- **Two daemons**: the LaunchAgent label owns the port; a second `serve`
  fails to bind and exits loudly. No split-brain by construction.
- **Upgrade**: `lop update` / `/update` run `lop mobile restart` when the
  LaunchAgent is installed. The daemon re-serves the new wheel's
  `mobile/web/dist`; phones reload on next open; cookies survive (keyed on
  the password, not the build). A developer `lop-update` snapshot still
  needs a manual `lop mobile restart`.
- **Approvals on terminal sessions**: a TUI-mounted approval card is answered
  at the terminal (the phone shows the wait and says so); phone-answering
  needs a resolution protocol the TUI card does not yet have. Sessions the
  phone spawned answer from the phone. This is a deliberate v1 boundary, not
  an oversight: racing two front ends over one modal is worse than a clear
  owner.

## Retry-envelope & generation-ledger lifecycle (one contract)

The full-screen subagent feature adds two pieces of durable lifecycle state that
share a single authoritative contract; every keep/clear/reconstruct decision
resolves to it, and a second ad-hoc rule beside it is a defect.

**The persisted retry envelope** (`lo-mobile-command:<sessionId>` in the phone's
`localStorage`) is the exact bytes of an instruction whose delivery outcome is
*unknown*. Its UUID is the identity of that body, so a retry replays the same
UUID and the daemon de-duplicates an already-admitted instruction instead of
running it twice. The rule (source of truth: `web/src/continuation-command.ts`):

- **Keep** across anything that leaves the outcome ambiguous — transport failure,
  HTTP **502/504/408** (acknowledgement loss *after* the daemon drained the frame
  to the runtime, not rejection), page reload, SSE reconnect, and navigating between the
  owner's own conversations. Envelopes are scoped **per session** and bounded by
  **count** (oldest evicted, never the active route), so an ordinary conversation
  switch never silently drops the recovery affordance.
- **Clear** only on a definitive end of *this UUID's* ambiguity or of its privacy
  scope: definitive acknowledgement, a pre-admission rejection status (any 4xx/5xx
  except 408/502/504), TTL expiry (24h), explicit discard, and logout / identity
  change / 401. Logout clears **all** scoped storage; the WebKit-safe path is the
  server-rendered login page's own inline clear script plus the api.ts 401 handler
  — it does not depend on the `Clear-Site-Data` header WebKit may ignore.

**The generation/epoch ledger** (`MobileDaemon._projection_generations`) orders a
session's projection epochs monotonically across process replacements, and is
deliberately *not* part of the bounded payload cache: a live/subscribed or durably
reconstructable route can outlive cache pressure that evicts its payload. When a
terminal or superseded route's payload is evicted while its ledger survives, a
**durable disk fold carries no process identity** and therefore re-materializes
the evicted payload at the retained epoch (never reopening the generation), so
detail/history/SSE reconstruction succeeds instead of fencing to HTTP 500. A
genuine late frame from an *old* process still carries its identity and stays
fenced. Only a truly-gone session — whose ledger was already pruned with its
payload unit — fences. See `capture_subagent_details` and the reconstruction
endpoints in `daemon.py`.

## Non-goals (v1)

- Push notifications (the `needs attention` badge and deep links anticipate
  a future service-worker push; not in this pass).
- Multi-user/ scoped tokens (single owner password, as with omp mobile).
- Editing files or browsing the filesystem from the phone beyond session cwds.

## Parity matrix (maintained per phase)

The phone's goal is parity with the TUI, using the desktop app as the
information-design reference (issue #1598). This table is the program's working
state: the row a phase changes is updated in the SAME PR that ships it, so the
list cannot rot between milestones. Numbers and spellings come from the Python
source of truth where one exists, ported to TypeScript with parity fixtures —
never re-derived per surface.

| Area | TUI | Desktop reference | Mobile status |
| --- | --- | --- | --- |
| Spend + context-window status | status band, `/context` | session status strip | **present** (phase 1) — the session screen's read-only status row; spellings are ports pinned by `web/src/lib/spend-context.parity.json` |
| Provider quota (`/usage`) | `usage_panel` | usage view | missing — needs a daemon-side fetch + cache, not just a render |
| Tool-card detail + copy actions | `tool_card`, `copy_picker` | run details / trace | partial — expand-on-tap exists, but the payload is a bounded window (8k output tail / 4k args); no copy actions (phase 2) |
| Session info / report | `info_panel`, `report_view`, `session_panel` | info + session panels | missing (phase 3) |
| Sidebar: pins, subagent layer | `session_sidebar` | chat sidebar | partial — subagent drill-down exists; pins and the layer view are missing (phase 3) |
| Conversation tags | — | chat sidebar tag chips + `/v1/desktop/tags` | partial — S2a ships the row labels on both lists and the assignment sheet (checkboxes, primary radio, two-step clear); create/rename remains desktop/agent-only. S2b adds **view-only grouping by primary tag** on the session list: a capability-gated, opt-in local preference (`lo-mobile-group-tags`) that regroups the daemon's own order, with ★ Pinned kept as its own top section and no tag/placement writes |
| Checkpoint rail (turn ticks) | — | checkpoint rail (`sessions.checkpoints`) | partial — the manifest is served read-only (`GET /api/sessions/{id}/checkpoints`); the phone's rail render is next (phase 4) |
| Skill invocation (`$name`) | `$name` at submit, `/skills` catalogue | — | **present** — the relay serves a per-session catalogue (`GET /api/skills?session_id=`, hidden skills included, each marked `hidden`) and expands `$name` on prompt/steer when the body carries `expand_skills: true`, answering with `skills: {attached, skipped}`; the composer opens a non-modal `$` picker gated on the `skill_invocation` capability, inserts per the TUI's span rule, and paints one keyed notice for a skill whose body had nothing to attach. The picker takes a tap — the pick fires on release, so a drag scrolls the list instead of picking — and a hardware keyboard: ArrowDown from the field enters at the first row, ArrowUp at the last, the same arrows walk the rows, Enter or Space on a focused row picks, and Escape from the field or a row closes the tray and returns the caret to the field (the field's own Enter still sends). While the tray is open those arrows move through the list instead of the lines of a multi-line draft, and ArrowDown at the last row stops there — it does not wrap. It matches a case-insensitive prefix (the TUI also fuzzy-matches), and a `$name` inside a slash command's argument stays literal on the phone. The tray is capped in the column's units (`columnCap`/`--lo-vvh`, so it yields to the on-screen keyboard rather than to `vh`), closes on a tap outside it, on the field's blur or on Escape, and never offers a catalogue name containing whitespace — the mention grammar ends at whitespace, so such a row could be picked but never fire. A `422 skills_too_large` refusal is shown as its own keyed sentence naming the remedy (remove a skill), not the retry line |
| Notifications inbox | `/notifications` page (L2) | notifications page | partial — the relay serves the reel read and write wire
(`GET /api/notifications`, `GET /api/notifications/{id}`, `PATCH /api/notifications`, `POST /api/notifications/seen`), the
`notifications` badge block on `/api/sessions` and `/api/sessions/events`, and the same token-bound bulk rules as the
desktop; the phone's screens are next |
| Wakes / schedules | `wake_panel` | schedules | partial — the armed index is served read-only (`GET /api/schedules`); the phone view and arm/cancel are next (phase 4) |
| Settings | `settings_view` | settings | missing (phase 5) |
| Move session | `move_picker` | move session | partial — the relay serves the peers' rows on the session list (`?include_peers`, SSE included) and the transfer verb (`POST /api/sessions/{id}/transfer`); the phone's move picker and remote-row render are next (phase 5) |
| Org chart / team view | `org_chart_view` | agent hub | missing (phase 5) |
| Analytics | `analytics_panel` | analytics panel | missing (phase 5) |
| Aside panel | `aside_panel` | — | missing (phase 5) |

Already on the phone: session list / view / agent view, past sessions, resume
and new session, transcript, steering, approvals and asks, model/effort
switching, slash commands, todos, subagent drill-down, image upload.

The cross-cutting parity guard (flagging a new TUI panel or command that lands
without a mobile counterpart, or an explicit "desktop/TUI only" exemption) is
still open; until it exists this table is maintained by hand, per phase.
