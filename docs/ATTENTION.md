# Viewed completion receipts

A mounted frontend, open terminal, watch lease or SSE subscription is not a
read. Completion state lives in the private `attention.db` under the configured
Local Operator config root. Pending questions and approvals have their own
lifecycle and are never answered or removed by a completion receipt.

## Identity and durability

Canonical identities distinguish `session/<durable-id>` from legacy persistent
`agent/<agent-id>` conversations. Selecting an agent profile does not alias an
ordinary session to that profile's persistent conversation. Followers acknowledge
through their authenticated runtime connection, not through their own PID.

The logical run journals its token before execution. A settled eligible outcome
is journaled after durable message persistence and imported idempotently into
SQLite. Error and interrupted outcomes can have an explicit outcome marker even
when no assistant message exists; an outcome marker carries an additive `cause`
(a machine token, from the harness's own cut-off vocabulary) and `reason` (one
operator-facing sentence) whenever it knows why the turn ended.

**The default flipped for an unfinished run.** Resuming an unfinished journaled
run records an **error** naming the cause, not an interruption: a cut-off the
harness cannot explain is not a stop. Only POSITIVE evidence of a deliberate act
— a recorded stop marker, or a deliberate rung's own `user-stop` cause — records
an `interrupted`. "Deliberate rung" means every route a person's stop takes:
the `stop` control op (`/stop`, `lop stop`), the in-process dispose a bare
`/stop` performs on a TUI-owned session, the phone's `abort` button and a
supervisor's `cancel`. An INVOLUNTARY teardown (a reload, an unmount, a session
swap) is a cut-off and keeps saying so.

`cause` is empty when the harness has no evidence at all — the reason then says
the cause could not be determined, and nothing names a mechanism nobody
observed. A cause is set only where one was established.

The one exception is a run that published its own outcome before the process
went away: that marker is replayed verbatim, so a deliberate stop that settled is
still an interruption. A marker that reports a CUT-OFF is also journaled at that
boot (`session_incident`), once per token, because the process that published it
could not journal it itself — `journal_incident` refuses once the session is
disposed, and the dispose rung sets that flag before the turn's `finally`
publishes.
Copied fork journals cannot reuse another conversation's token.

By default a receipt names the **current completion**. As before, success
means the conversation is read. A stale token while the conversation is
unseen is refused with 409 (`superseded_completion_token`, `detail.code` on
Desktop and `code` on mobile); bulk calls report `superseded` for that item.

Desktop may explicitly target the latest retained direct reply with
`human: true` on a single `/seen` body (also forwarded to the owner) or on
an individual bulk item. Send it only when the rendered `human_unread` token
A differs from the current completion B. That advances the same watermark
**only through A**: a 2xx can return `human_unread: null`, `unseen: true` and
B's token. Another direct reply C supersedes A even with this opt-in.

The relay advertises `capabilities.human_unread: 1` on the list and
`attention.human_unread_supported: true` on conversation projections. The
latter is a relay-only addition: older relays could pass through a
`human_unread` value without understanding the receipt. An observed retained
reply uses `target: "human_unread"` beside `completion_token` on the mobile
single request or **each applicable bulk item**, never a batch flag. The TUI
sends the same target to its attached owner only after the reply's own anchor
passes the usual visibility, focus and recheck gates. Without that target,
including a bare mobile `human: true`, the old current-completion rule holds.
Unknown targets are refused. A successful retained read proves the matching
conversation, `human_unread: null` and an acknowledged revision exactly at A;
the distinct later head remains `unseen: true`. An old owner refusing A is not permission
to acknowledge B instead. Explicit null settles the human lane: automatic
view receipts may fall back to the broad head **only** if `human_unread`
is absent. A displaced failure without a message gets one historical notice
under its original provisional anchor, never a new stop or retry action.

Mobile list rows include `human_unread` (object below or null), `running`,
`pin_order` for pinned rows (zero first), and `agent_unread_at_ms` and
`ask_opened_at_ms` when available. The latter clocks come from the grouped
notification query and outstanding conversation asks, not journal activity
or inbox-only Team Bridge requests. Unseen local rows carry the optional
`completion_revision` pair: when there is no direct token, explicit list
reads require the badge to match that rendered revision. A peer's row
carries only shareable work state and local pin preferences; a mirrored
question has `pending_queued: true` and `pending: null`, not a gate. These optional
additions do not redefine `unseen` or the aggregate at `/api/attention/unread`.

Runtime epoch, transcript mtime, heartbeat time and stream sequence are not
completion clocks. The SQLite engine serializes writers across processes. All
schema objects initialize in one transaction; readers of a positively identified
empty, not-yet-initialized database see no published completion. Corrupt bytes or
missing tables in an established schema remain errors, never a false read state.

**A publication that lost to a busy store is retried IN THIS PROCESS, not only at
the next boot.** The store ADOPTS WAL on its write path (opportunistic and per
file -- see `AttentionStore._adopt_wal`): on a converted store a reader takes a
snapshot and is never blocked by a writer, and a writer's `COMMIT` stops waiting
on readers at all, which removes the machine-wide read/write interlock the
2026-09 incident lived in. Writer-against-writer serialization remains, and
under that contention a `publish` can still exhaust its bounded retry budget and
be DEFERRED -- the outcome is durable in the transcript journal from before the
publish, which is what makes deferring honest. (A store that has not converted
yet -- an older build's first write, or a filesystem that refused WAL -- keeps
the rollback journal's older behavior, and the budget is sized for it.) The
user-facing writes that used to have NO retry -- clearing a conversation
(`acknowledge`), the sidebar clear-all (`acknowledge_many`) and the
notification claim/release -- now ride the same bounded retry, so a contended
clear waits the store out instead of answering "Read state is busy"; when the
budget is exhausted those writes refuse with the classified busy answer and
nothing was written, which is why the marks stay unread in that case. What used to follow was
nothing: the next boot's `bootstrap_transcript` re-imports the journal, and a
session that finishes a turn and then sits idle — which is what a finished
session is — never boots again. The completion therefore never reached the store,
and since that row is what raises the notification and draws the sidebar's
unread mark, both stayed silent for a turn that had in fact completed. The owning
session now runs a bounded REPUBLISH LADDER (four rungs, ~86 s of exposure) that
republishes the journal's LATEST marker, and an attached viewer FIRES THE PARKED
RUNG early on its next tick (the tick itself never touches the store, so the
attempt count stays the ladder's four), so the ordinary repair lands within about
a second of the store clearing.

**A republish of a token the store ALREADY holds is a no-op; a republish of a
DEFERRED one is a new row with a new `sequence`.** `publish` is
`INSERT OR IGNORE` keyed on the token, so a token already in `completions`
inserts nothing — no second row, no second `sequence`, no duplicate banner
(`claim_delivery` dedupes on that sequence). But a DEFERRED completion is one
that never reached the store, so its first successful insert IS a new row taking
a fresh `sequence` — which matters, because `sequence` is INSERT order and
`state_many` reports `MAX(sequence)` as the conversation's newest completion. A
rung that read the journal and then lost the store to a NEWER turn of the same
session would therefore insert the OLDER completion on top, leaving the newer one
never unread again once a client acknowledged the highest sequence. The session
serialises its own journal-read-then-insert against its own turn-end publication
with one lock, so a newer completion cannot be outranked by an older one; neither
`receipts` nor `deliveries` is touched either way, so an already-read completion
is never revived.

If the whole ladder is exhausted (and no newer marker arrived while its last rung
was trying, which would restart the budget) the latch is cleared and the journal
left to the next boot, as it was before, said once in the log rather than once per
poll.

## Read APIs and transports

`AttentionStore.state_many(conversations)` returns a consistent map keyed by
canonical identity on one read-only connection. Run it in a worker and merge the
returned map on the UI loop; do not open one connection per list row. The state
contains:

- `conversation_id`
- `completion_token`, `anchor_id`, `kind` (`complete`, `error`, `interrupted`)
- `cause`, `reason` — the machine token and the operator-facing sentence for a
  non-`complete` outcome, both `""` when there is nothing to say (every
  completion, and every row written before this vocabulary existed)
- `unseen` (all completions, not a sidebar eligibility flag)
- `human_unread`: `{sequence, completion_token, anchor_id, kind, at_ms}` or
  explicit `null` (older servers omit it). A visible reply or failure after
  actual human input counts, not inherited origin, notification eligibility,
  internal messages, agent-shell exec submissions (including resumes), an
  unconsumed prompt or an injected continuation. Its original token, anchor
  and clock survive later ambient work and replay. If a direct write defers,
  the next ambient journal snapshot carries the owed marker and publishes it
  first. This uses the existing latest-marker index, not a transcript scan.
  Old records without evidence do not acquire a direct-input stamp. The
  origin-only peer catalogue carries the read target, not ambient anchors.
  Open asks, approvals and unread `notify` revisions are separate: reading
  this token neither resolves a decision nor reads an inbox item. The existing
  notification list's session counts include a sibling `agent_unread_at_ms`
  map, independent of the priority-filtered badge totals.
- `revision: [completion_sequence, acknowledged_sequence]`

The canonical frontend and mobile projection carry additive `attention` state.
Runtime capability `completion-ack-v1` enables `acknowledge_attention` with
`completion_token`. Its successful operation ack frame retains the legacy string
`detail` and adds the owner's resulting `attention` state; followers must apply
that answer before returning rather than waiting for a later projection push.
A refused operation carries no replacement attention state. Mobile `POST /api/sessions/{id}/seen` takes the same token in
a JSON object: missing legacy bodies return422, unknown/foreign tokens409,
superseded tokens409 carrying `code: superseded_completion_token`, unknown
sessions404, and unauthenticated callers401. Its bulk sibling
`POST /api/attention/seen` clears the receipts a caller enumerated
(`{"items": [{"session_id", "completion_token"}, ...]}`, 1..500) in one
write, answering per-item verdict buckets `read`/`superseded`/`unknown`
under the same not-a-sweep rule; a batch that clears nothing is still 200,
and a dead or foreign item is `unknown` for that item rather than a 404 for
the call. Reads and subscriptions do not
mutate the receipt store.

The relay's aggregate unread read is `GET /api/attention/unread` (auth-gated
like the rest; a 404 on an older relay means "unknown", never zero):
`{count, revision, degraded, conversations}`. `count` counts conversations
-- a conversation with three unread completions counts once -- over the same
rows `GET /api/sessions` serves, under the listing's own predicate (the
user's own conversations: subagent and scheduled origins are out, as are
conversations with no directory); `conversations` lists exactly the unread
rows, in the listing's order, each with its current completion token, kind
and revision pair; `revision` is the store's equality token (compare it,
never order by it). The same numbers ride the list payload as a top-level
`unread` block, a SIBLING of `degraded` rather than a member of
`capabilities`: a missing capability key reads as "this build lacks it",
while an absent `unread` must mean "unknown -- do not touch the badge".
Whenever `degraded` is non-empty (the store or the listing could not be
read), `count` is absent from both surfaces rather than 0: a store that
could not be read is not an empty pile.

Every `conversations[]` row also carries a `push_handle` -- the opaque
per-machine handle that push deep links use to land on one conversation. It
is minted deterministically from the conversation's identity under a private
key file in the config root; deleting that file rotates every handle at
once. Handles ride these aggregate rows only: never the `sessions` listing,
and never the list payload's `unread` block. A cold tap resolves one back to
its conversation with `GET /api/push/conversation/{handle}` (auth-gated like
the rest): `{"session_id": "..."}`, or a clean 404 once the handle is
unknown -- after a rotation, or for a conversation that no longer exists.

The relay maintains its existing projection ordering while alive. A new,
authenticated and source-fenced SSE connection starts with an authoritative
snapshot; its first projection may have a lower counter after daemon restart.
Retired sources cannot publish callbacks or close the current connection.

The desktop app is a `claim_delivery` claimant like any other, with
`backend="desktop"`. It reaches the primitive through `POST
/v1/desktop/sessions/{id}/notified` (`{completion_token}` →`{claimed}`), which
is cold: no bridge is acquired and no runtime is started, because a completion
worth announcing usually has no owner alive. With the desktop window unfocused
a session's `live_state` is `idle`, so a TUI observer and the desktop are both
eligible for one completion and the watermark picks exactly one — a losing claim
is the arbitration working, not a fault. The `backend` column is diagnostics
only; no decision reads it, since a claim consulting anything beyond the
monotonic sequence would stop being clock-free.

**The claim never advances the read watermark.** `claim_delivery` writes
`deliveries` alone, so `unseen` and the sidebar's mark survive a banner
untouched and a conversation can be delivered-and-unread indefinitely. The
desktop route therefore does not reuse `/seen` and must not be routed through
any foreground-receipt guard: that guard demands a focused window, which is the
exact opposite of when a notification fires. Claim-then-deliver also means the
claimant must BE the deliverer — the app claims immediately before constructing
the OS notification and after its focus gate, because a claim taken for a banner
it then suppresses would mark the completion delivered to nobody, for good.

## Who raises the banner: the eligibility ladder

`claim_delivery` arbitrates among surfaces that are ALREADY eligible. Eligibility
itself is a separate decision, first match wins, and it is a gate rather than a
race — a surface that is not eligible never takes a claim, so the watermark stays
free for the one that will actually deliver:

1. **A surface is WATCHING the session** — a TUI attached to it, a phone, or a
   desktop window genuinely displaying it. The card is in band; no OS banner is
   raised. The predicate is VISIBILITY (`RuntimeServer.watching_surfaces()`),
   never `notification_surfaces()`: the latter answers "could a banner reach
   somebody somewhere", and using reachability to suppress meant "this machine
   can banner" read as "a human is reading X" — with the panel on X and the
   window behind another app, every OS surface went quiet while nobody looked.
2. **A notify-capable desktop app** on this host claims the completion kind. The
   machine-wide feed (`docs/DESKTOP_API.md`) composes and publishes it, so the
   runtime and a TUI stay silent.
3. **A TUI is running anywhere on this machine** — its 1 s background announcer
   raises it. Its viewer record is the signal, so a crashed TUI does not hold
   this rung forever.
4. **Nothing** — the session RUNTIME raises the banner itself. This rung did not
   exist before: with no TUI and no app, a finished turn was announced by
   nobody. It claims with `backend="runtime"` and hands the claim back through
   `release_delivery` when the spawn reports nothing went out, because a
   watermark asserting a banner nobody received is the silent hole that
   primitive exists to close.

Rung 4 is a GATE and not a claim race, deliberately: the runtime learns about a
completion at turn settle, EARLIER than the feed's 100 ms poll or the TUI's 1 s
tick, so an arm that announced unconditionally would win every completion and
make both richer paths dead. Eligibility first, claim second.

**Rungs 2 and 3 are narrowed by KIND**, and the gate path is not touched. The
machine-wide presence advertises `can_notify_kinds` (`["complete","error"]`)
because the feed carries completions only; a parked `ask`/`approval` therefore
keeps the per-session lease and the per-session backend toast it has today.
Widening that suppression to the machine-wide lease would have silenced a
background session's parked question with nothing to replace it.

**A burst is capped.** At most `BURST_LIMIT` (3) individual banners per poll, on
both transports (the feed's frames and the TUI's own announcer, asserted equal by
a test). The remainder is announced as ONE digest naming the count rather than
dropped, and the feed's digest carries the member session ids so a click can land
on the catalogue instead of on an arbitrary member.

## What a frontend can acknowledge

The selected result must actually be rendered, uncovered, and visible in a
focused foreground interface. Old scrollback, loading, a covering screen or a
child-agent page does not qualify. Terminal startup's default Textual focus
value is not positive evidence. On macOS cmux, the bounded off-loop probe also
checks the frontmost application, the same socket's kernel peer PID, and the
key visible window's selected workspace and terminal surface.

Focus evidence is obtained, not assumed — and where it can be MEASURED, it may
be re-taken on a bounded cadence rather than only on the terminal's focus
report. A terminal that was already focused when Textual enabled focus reports
sends none, so an app that starts focused would otherwise never acknowledge what
it displays; on macOS cmux the probe's verdict is that same evidence, so a
poller with no report may ask again at most once every 30 s. Terminals where the
probe answers from the environment rather than from a measurement (a plain
terminal, where its True means only that no `CMUX_*` variable is set) keep the
stricter rule: they wait for a real focus report.

Mobile transcript rows carry `text_complete`. `final` means streaming settled;
it does not prove transport retained the final row's ending. Both runtime and
relay serialization preserve `text_complete=false` when clipping a row. Missing
metadata from an older runtime is unknown, not permission to acknowledge. Only a
rendered anchor with both flags true qualifies. Unrelated degraded rows do not
prevent acknowledgement of a complete result. If a capped result cannot be
hydrated in full on the phone, it remains unread until a full surface views it;
this contract does not add a new full-text mobile viewer.

### A gesture may acknowledge what a surface ENUMERATES (R10)

The rule above is per result. Clearing a whole pile is the one place it is
deliberately relaxed, and the relaxation is narrow enough to state:

**An explicit user gesture may acknowledge the completions a surface
enumerates, token-bound; no automatic path may acknowledge anything.** The
surface sends the completions it actually rendered — one `(conversation,
token)` pair each — and the store compares every pair against that
conversation's CURRENT completion (or the explicitly selected Desktop reply
target above) inside one write transaction. A completion
published after the render is not in the batch, so it stays unread, and the
caller learns which items did not clear (`superseded`, `unknown`) rather than a
success that moved a watermark no surface can see. Clearing is therefore not a
sweep of "everything unread": it is the same observed-token rule applied to a
list, and `acknowledge_all()` does not exist on the store for exactly that
reason.

The explicit half is load-bearing too. A timer, a poll, a subscription or a
focus change may never reach the batch operation, and nothing here changes the
per-result rule for the surfaces that acknowledge one at a time. The TUI's
`/unread read` (formerly `/notifications read`; the name moved to the
Notifications page, decision D2) renders the set it is about to clear — one catalogue read,
painted before the write — and acknowledges exactly that read's pairs, so the
rows a user clears are rows they were shown, including the one that finished
while they were typing; the desktop clears the rows its sidebar holds, and only
with its window in the foreground (`guardForegroundReceipts` covers the op by
name). Reading is still not notifying: `deliveries`, the supersede log and the
completion rows are untouched by a bulk acknowledgement, so an already-delivered
banner stays delivered and nothing read can be resurrected as unread.

Two more things this relaxation depends on, both stated because they are easy to
re-derive differently:

- **A store that could not be READ is not an empty pile.** The empty states
  (`No unread completions.`, `Nothing unread.`) are findings, and a failed read
  supports neither. Both surfaces therefore branch on ONE classification —
  `session/store_failures.py`, consumed by the desktop ladder and by the TUI —
  whose codes and log levels decide the condition and the ink (contention is
  retryable; a full disk and an unopenable store are not). The SENTENCE is
  composed per surface AND per route, deliberately: the classifier's strings are
  the send path's ("the message could not be written", "send it again") and are
  false about a receipt clear, which has no message in it — so both the TUI's
  command and BOTH desktop routes that clear receipts (`POST
  /v1/desktop/sessions/{session_id}/seen` and `POST /v1/desktop/attention/seen`,
  through `receipts_refusal`) compose their own. All three
  surfaces say the same things — which condition they met, what could not happen,
  and whether retrying is the remedy. A failed read also means no write: an acknowledgement that cannot be
  verified is not a receipt.
- **The word is `unread` on both surfaces, and `unseen` is the store's field.**
  The TUI's sidebar tooltip for the same mark says "Unseen completion"
  (`CatalogEntry.status`), so one app spells the state twice. That is recorded
  rather than fixed here: `unread` is the word the desktop half ships in its
  control, its receipts and its row tooltip (and the word this document uses for
the watermark a human read), while `unseen` is the column an `AttentionState`
  carries. Two words with one meaning, owned by two layers, is a smaller defect
  than three surfaces renaming a status string — but it is a defect, and this is
  where a future round should look before it moves either one.

## Inbox items: rung 0 and in-view auto-read

The Notifications page (`docs/design/notifications-inbox.md`) holds items agents
post with `notify` plus the open asks. Its items are a SECOND store
(`notifications.db`) beside `attention.db`, with their own read and delivery
marks, and the two stores never acknowledge each other: reading a completion
never reads an item, and reading an item never reads a completion.

**Creation is always unread.** Matching session presence and fresh activity
are not item-specific evidence: the operator may be scrolled up, in a child
view, behind a modal, or the new callout may not have rendered. Machine-wide
OS idle time also includes activity in another app or pane. Neither signal
acknowledges a new revision. Persist unread, publish/render the anchor, then
accept a per-item token-bound receipt with fresh post-update input. Readable
history remains available. The banner lane may use a short bounded grace and
must re-check read state before delivery; presence alone never clears it.

**VPN keep-alive alerts are global inbox items.** The VPN supervisor claims one
alert per manual-action breaker. A distinct breaker updates the same keyed row,
starting a new unread revision even when the wording is identical; an explicitly
dismissed row remains dismissed under the usual inbox policy. The VPN item has
no transcript anchor, so opening a conversation cannot mark it seen. Use the
inbox's explicit read action. A stored item does not prove a banner was shown.

**In-view auto-read is the per-result rule applied to items.** A surface may mark
an item read without a gesture only through `POST /v1/desktop/notifications/seen`,
and only per item: the item's own rendered `revision` and `anchor_id`, rendered,
uncovered and visible in a focused foreground interface, with a fresh input
edge. The server re-checks what it can — the item belongs to
`evidence.session_id`, the revision and anchor are current, and
each item's own `visible_since_ms` (or the batch fallback when absent) is not
before that item's current revision, visibility precedes input, input is not
future and is within 120 s, and the anchor has stayed visible after input for at
least 1 s on desktop (positive elapsed time on TUI). A window or app focus gain
is never an input edge: only trusted pointer/key/wheel events on desktop, or
key/mouse-down on TUI, count (D12) —
and answers `skipped` with the reason (`unknown`, `stale_revision`,
`anchor_mismatch`, `stale_evidence`, `already`) otherwise. The desktop sends it through the foreground
receipt guard (`notifications.seen`), like the existing receipt ops.

**The phone's receipt door (D11).** The relay's `POST /api/notifications/seen`
accepts `surface: "native"` with `touch`/`press`/`scroll` edges and applies the
same per-item re-checks below; an accepted row records `in_view` with
`read_surface: "native"`. Any other surface is `relay_surface_mismatch`.

**One banner per item per 30 minutes** (contract §1.3, D15). Every banner rung
claims through `claim_delivery`, which refuses inside the cooldown: a keyed
update still bumps the row, its revision and the badge, and raises no banner. A
claim or release moves no list watermark (D14), so a bulk confirm that was armed
before a claim still applies to the same rows afterwards.

**The TUI's evidence** (`tui/notifications_attention.py`, on the 1 s attention
poll) is the completion anchor's own rule applied per `notify` card: one
screen (no modal), a focused app, no session transition, the transcript
displayed (no full-page mode over it), the card's last row inside the viewport
and the screen's hit test at that row landing on the card. A card's first
visible tick stamps `visible_since_ms`; scrolling it off drops the stamp. A
REAL focus report is required (Textual's startup focus value is not evidence),
and the input edge is the last real Key/MouseDown the app saw, which must be
no earlier than the card's visibility. It submits through the same
`notifications.items.apply_seen` the route calls, `surface="tui"`, so the store
re-checks it exactly as it re-checks a desktop receipt. Measured negatives that
stay unread: no focus report yet, a key before the card rendered, a full page
covering the transcript, a newer revision of a keyed item, another session's
item with the same anchor, and a card scrolled off.

**No automatic path may acknowledge in bulk** (R10). Mark-all-read and dismiss-
by-session are explicit gestures, token-bound: they carry the `through_seq` the
surface first observed (the answer's `high_water`) PLUS exact `observed`
id/revision tokens. Explicit All gestures enumerate the entire requested
scope under that frozen boundary, then write batches of at most 500 tokens;
neither late asks nor updated revisions enter the action. By-id writes carry the `revision` the surface
rendered. An open ask is never dismissed through the reel (`skipped: live_ask`,
ask log untouched); settling it goes through the existing reasoned door.

## Upgrade boundaries

Initial historical bootstrap compares known legacy `mobile-seen.json` stamps
against actual final-message timestamps, not metadata mtimes. Unknown old
history retains the historical no-flood baseline. Relay startup imports its
bounded recent100 retained user conversations; other histories import when a
Session loads them. Running old owners and relays must restart to adopt the new
capability; they cannot acquire new behavior from an updated file on disk.

Desktop adoption belongs on its canonical session API and existing native IPC
boundary. It must not equate a watch/notification lease with a durable read.
Previously delivered native OS/cmux notifications have no common token-specific
withdrawal API: this contract synchronizes viewed/unread state, not notification
center history or notification-click side effects.
