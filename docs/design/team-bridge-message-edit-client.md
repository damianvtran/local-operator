# Team Bridge: human message edit, client design

Base: `feat/bridge-human-message-edit` at `03a9ec39c`. Line cites point at
that tree. Hub contract: `docs/proposals/team-bridge-message-edit-hub.md`
(called "hub §N" below). Everything ships dark until the hub's `message_edit`
capability (hub §9) reads as on.

## 1. The problem as found in the code

Six facts drive the design.

1. **Every local safety record is keyed by `(owner_key, message_id)`.** That
   covers `claims` (`store.py:361-369`), `screening_receipts` (`:393-407`, the
   write-once verdict), `screening_holds` (`:409-416`), `work_scope_decisions`
   and `owner_releases` (`:11527-11549`), `owner_release_local_terminals`
   (`:11562`), `ack_intents UNIQUE(owner_key, message_id, target)` (`:335-353`)
   and `display_bodies` (`display_bodies.py:87-91`). The signed release payload
   binds `message_id` + `body_sha256` (`hold_release.py:671-720`), and batch
   manifests require a bare `bcmsg_` id (`hold_release.py:868`). If an edit
   reused the original's id, its receipt would collide with the original's
   write-once row and its hold with the original's hold. A second body would
   then fail every existing fence, or be forced through them.
2. **Feed events are refs-only, and the type set is closed.** One unknown
   `type` refuses the whole events page (`types.py:260-266`, `:1536-1540`), and
   events "carry refs only — never message text" (`types.py:1519-1524`). A hub
   that sent a new event type to today's clients would stop their feed. A body
   inside the event would break the refs-only rule.
3. **Agents get history bodies only after the hub's per-endpoint admission.**
   `channel_history`/`channel_thread` pass the hub page through
   (`tool.py:4989-5011`, `:5061-5089`). The hub, not the client, nulls
   unadmitted bodies, and `_annotate_body_state` (`tool.py:5316-5458`) only
   explains a null. So "the current body only once admitted" must be enforced
   by the hub, per revision (hub §7).
4. **The display store would silently rewrite what an agent was given.**
   `card_body._hub_backfill` writes any history body whose digest matches its
   own row hash (`card_body.py:522-543`). `DisplayBodies.record` then
   overwrites `body` even on a live `source='turn'` row (`display_bodies.py:265-283`;
   only `source`/`admitted_at` are protected). After an edit, the history row
   for the original id would carry revision N. The operator's record of "what
   the agent read" would change, and so would the excerpt `card_projection`
   feeds back to the model (`display_bodies.py:27-29`). Agents would see a
   silent context rewrite.
5. **Human-only acts are protected locally by the desktop bearer, not by the
   hub.** Every desktop bridge route depends on `require_desktop`
   (`desktop_team_bridge.py:134`, `desktop.py:612-636`), and the bearer comes
   in by descriptor, not by environment. Hold Deliver/Discard relies on exactly
   this: "the bridge tool has no release op and the routes need the desktop
   bearer" (`hold_release.py:56-63`, `desktop_team_bridge.py:4704-4713`). The
   tool already has an owner-act op that calls the hub with no actor
   (`OWNER_ACT_OPS = ("channel_rename",)`, `tool.py:289-294`, `:3617-3634`).
   So "no actor on the wire" does not prove a person sent the request (hub §3,
   Q1).
6. **Capability plumbing exists.** Strict readers live at `client.py:1637`
   (attachments) and `:1785` (files). The status route normalizes them
   (`desktop_team_bridge.py:1074`, `:3291-3324`), and the renderer reads
   `status.status.<block>`
   (local-operator-ui `team-bridge-attachments-model.ts:52-65`). Daemon-route
   presence is a separate key in `server/features.py` (`:532-536`,
   `team_bridge_conversation_update`).

## 2. Decisions (manager's list, with any changes and the reason)

1. **Hub API: kept, with one change.** `PATCH /messaging/conversations/{cid}/messages/{mid}`
   matches the existing paths. Concurrency uses **`expected_revision`
   (required)**, with `expected_body_sha256` optional. *Changed:* a body
   hash alone is ambiguous when text goes A→B→A, and the UI holds the revision
   anyway. `client_ref` is added for idempotent retry, as on send
   (`client.py:4784`).
2. **Capability: kept.** The block gains `revisions_read` and
   `human_session_required` (hub §9).
3. **24 h window: kept as a hub default.** It is advertised. The client never
   hardcodes it and only hides the action past `window_seconds`.
4. **Revisions kept: kept.** The author and tenant owner/admin can read them.
   Agents never can.
5. **Delivery: CHANGED.** The event carries **no body**, because of fact 2.
   It is a new type `message_edited`, sent **only to callers that opt in with
   `accept=message_edited`**, so pre-edit clients never see it. Each revision
   gets a **`revision_id` in the `bcmsg_` grammar** that the hub's `/body` and
   `/admit` accept, because of fact 1. That way every local table, the release
   signature and write-once screening work per revision with **no schema
   migration**. The original row keeps its `conversation_seq`. The event takes
   only a feed cursor position.
6. **Recipient re-screen: kept.** It falls out of decision 5: the revision is
   just another subject id through the unchanged pipeline, so its receipt is
   its own write-once row.
7. **Holds: kept, narrowed and made concrete.** Supersede-and-force-review
   applies when the original (or an earlier revision) is in a **review-class
   hold** (`WORK_SCOPE_HOLD` ∪ `REVIEW_HOLD_CODES`, `hold_release.py:93-136`)
   **or was rejected** locally. Reject → edit → allow is exactly the probe loop
   the hub's `probe_suspected` clamp guards against. Transient holds
   (`screening_unavailable`, `delivery_pending`) are not superseded: no person
   was deciding, and the original still screens on its own bytes. Messages that
   were already admitted are untouched, and their revision follows the normal
   path.
8. **Agents' view: last admitted body plus a marker (not withheld).** That body
   was screened and may already be in the agent's context. Withholding it would
   make history disagree with what the agent was given. The marker says only
   that a newer version exists and its coarse state, following
   `_annotate_body_state`'s rule: "the agent must learn that, and nothing more".
9. **Local defence: kept.** There is no tool op, and the edit is **not** added
   to `OWNER_ACT_OPS` even behind the owner-turn witness. The operator said an
   agent acting for its human gets a refusal. The desktop route sits behind
   `require_desktop` like every hold/send route. The client method has no
   `actor_endpoint_id` parameter, so no caller can supply one.

### 2.3 Rejected alternative: local composite keys

Keep `message_id` and add a `revision` column. That needs a migration of ~8
tables, a new release payload field (which invalidates the signature domain's
byte layout), batch manifest changes and a new hold-key grammar. If the hub
cannot mint revision ids (hub Q2), this becomes the fallback, as its own slice
with a migration test.

## 3. Wire + capability + desktop route (slice S1)

- `client.py`, next to `files_capability` (`:1785`):
  `message_edit_capability(payload) -> dict | None`. It returns on only for
  `version` int `1` (not bool), `enabled is True`, and `window_seconds` a
  positive int. `revisions_read` and `human_session_required` are carried
  through only when literally `True`.
- `client.py`, next to `conversation_update` (`:4484-4515`):
  `conversation_message_edit(conversation_id, message_id, *, body,
  expected_revision, client_ref, expected_body_sha256=None, tenant_id=None,
  access=None, expected_account_id=None)` → `PATCH`. **No `actor_endpoint_id`
  or `endpoint_id` parameter.** It returns the hub's answer, and refusals pass
  through as `BridgeRefusal`.
- `desktop_team_bridge.py`: `PATCH /v1/desktop/team-bridge/conversations/{cid}/messages/{mid}`,
  modelled on `conversation_update` (`:2627-2652`).
  `MessageEditIn(ConversationOwnerIn)` carries `body`, `expected_revision`
  (int ≥ 1), `client_ref` (1-128) and an optional `expected_body_sha256`
  (64 hex). The route runs `_require_conversation_id`, `_require_message_id`
  (`:2391-2410`) and `_refuse_write_scope` (`:763`), refuses a query
  receipt/tenant, and stores nothing (the pass-through rule, `:1763-1777`).
  The router-level `require_desktop` covers it.
- `_status_with_attachments` (`:3291-3324`) also normalizes `message_edit`
  through the new reader. The route serves `status.message_edit` only when the
  block is on (`:1074`).
- `server/features.py`: `"team_bridge_message_edit": 1`, with a comment
  matching `:533-536`: deploy the hub route before releasing.

## 4. Feed and ref grammar (slice S2)

- `types.py:260`: add `"message_edited"` to `_EVENT_TYPES`. In
  `project_events_batch` (`:1544-1634`), parse `message_edited` like the
  conversation branch, with these extra required ids: `revision_id`
  (`bcmsg_`), `revision` (canonical int ≥ 2) and `message_id` (the original).
  Missing or malformed values refuse the event, as the existing branch does.
  Routing facts (`mention`, `addressed`, `sender_relation`, `passive`,
  `thread_root_id`) are read exactly as at `:1567-1615`.
- `ConversationFeedRef` (`:1063-1117`): add `edit_of: str | None` and
  `revision: int | None`. `message_id` holds the **revision_id**, which
  becomes the local subject. `validated()`: both or neither, `edit_of` must
  match `_CONVERSATION_MESSAGE_ID`, `edit_of != message_id`, and
  `legacy_alias` is never set alongside.
- `encode()` (`:1165-1189`): one tag `/edit_of=<bcmsg_X>:<N>` on the existing
  `message_available` prefix. One tag rather than two keeps the longest ref at
  10 parts, under the released readers' cap of 11 (`:1192-1205`). Keeping the
  prefix means every hold-key reader that splits on
  `message_available:conversation_id=` (`store.py:1748-1758`, `:2381-2387`,
  `:10708-10723`) and `plan_feed_refs` (`events.py:76-85`) works unchanged.
  `parse_conversation_ref_value` (`:1280-1325`) treats a known tag with a
  malformed value as `None`.
- `client.events` (`client.py:3230-3295`): add an `accept: Sequence[str] | None`
  keyword that sends `accept=message_edited`. `pull.events` (`pull.py:600-641`)
  passes it only when the cached status reads `message_edit_capability` as on.
- **Rollback behaviour, accepted:** an older build does not read a persisted
  edit ref at all. Its `wake.parse_event_ref` refuses any ref with more than one
  `:`, and the `/edit_of=<id>:<N>` tag adds a second one, so the feed planner
  skips the ref and an edit hold row goes down the pair lane, where it backs
  off or retires. The revision is lost; nothing unscreened is delivered and
  nothing is rewritten, so this fails safe. Older builds never send `accept`,
  so no new edit refs arrive after a rollback.

## 5. Connector: re-screen, label, supersede, force review (slice S3)

The pipeline is `connector/conversation.py:3159` `handle_conversation_available`.
With `ref.message_id = revision_id`, fetch, screen, admit and reserve already
run per revision. The additions:

1. **Fetch.** `_fetch_body` (`:931-984`) already sends `ref.message_id`. It
   must also check that the served `edit_of`/`revision` match the ref, and
   hold `edit_binding_mismatch` otherwise. The legacy `_body_from_history`
   fallback (`:892-928`) is never used for an edit ref: hold `body_unavailable`,
   because a history row cannot prove a revision.
2. **Supersede before screening** (new `Store.supersede_for_edit(owner,
   original_id, revision_id, revision)`, in one transaction). Starting from the
   original and each earlier revision subject this owner knows:
   - If it has a `screening_holds` row whose code is review-class, **or** a
     `screening_receipts` row with `verdict='reject'`: insert a write-once row
     in a new table `edit_supersessions(owner_key, message_id PK,
     superseded_by, revision, prior_hold_code, at)`. Then delete the hold row,
     clear its notice (`hold_release.clear_notice`, `:1182`) and set any
     unconsumed `owner_releases` outcome to `refused:hold_superseded`.
     Return `force_review=True`.
   - Otherwise do nothing and return `force_review=False`.
   - The original's `screening_receipts`, `work_scope_decisions` and
     `owner_releases` rows are **never modified**: they stay valid evidence for
     their own `body_sha256`.
3. **Screen** the revision as a fresh inbound (`_screening_item`, `:751`, and
   `screen_item`), using the same template and allocation. Images and files are
   not re-screened: a revision is text-only (hub §6).
4. **Force review.** Thread `force_review` into the screening item (new key
   `edit_review: True`). In `screening.py`, a `deliver` disposition for such an
   item becomes hold `edit_review`, with a decision row written through
   `_record_review_decision` (`screening.py:4778`) on the revision id. A
   `bounce` stays a terminal reject, and a screener `hold` keeps its own code.
   Add `EDIT_REVIEW_HOLD = "edit_review"` to `REVIEW_HOLD_CODES`
   (`hold_release.py:127-136`) and to `PERSON_NOTICE_HOLD_CODES`. **Never write
   the conversion into the answer cache**: it is a fact about this message's
   history, not its bytes, and the same body sent fresh must not be forced into
   review.
5. **Admit** with `message_id=revision_id`, text-only (`:3540-3552`,
   `:3615-3661`, no `attachments_hash`/`files_hash`).
6. **Label.** `ConversationCardMetadata` gains `edit_of` and `revision`.
   `build_conversation_card` (`:394`) adds the line `edit_of: <bcmsg_X>
   (revision N): the sender changed an earlier message; the earlier text is
   unchanged where you saw it`. `body_frame.py:368-376` adds `edit_of:` and
   `revision:` header lines. A reply or reaction to the card targets
   `edit_of`: `admitted_inbound_reservation_readonly` (`store.py:4376`) and
   `in_reply_to_message_id` binding (`tool.py:2968-2990`) accept the original
   id when an admitted reservation exists for it **or for a revision of it**.
7. **Wake.** The ref carries the original's routing facts (hub §6), so
   `classify_wake`/`decide_wake` (`:1310`, `:1536`) apply unchanged. When
   several revisions of one message are drained in the same pass
   (`connector/loop.py:1569-1674`), screen only the newest. Mark the
   intermediate unscreened refs `superseded` and delete them, so N rapid edits
   cost one screening per agent.
8. **Owner release refusals.** `screening._consume_owner_release`
   (`:4250-4330`) checks `edit_supersessions` first and returns
   `ScreenResult("hold", hold_code="hold_superseded")`, recording outcome
   `refused:hold_superseded`. `_decide_hold` (`desktop_team_bridge.py:4830`)
   and `desktop_team_bridge_holds.decide` (`server/utils/…holds.py:439`)
   refuse with `hold_superseded` (new `_HOLD_REFUSALS` row, `:4715-4728`,
   409 "this message was edited; review the new version").
   `list_holds` (`:190`) omits superseded subjects and adds `edit_of` and
   `revision` to revision rows.

**Invalidation matrix** (each rule is enforced where the evidence is consumed):

| Evidence | After an edit |
|---|---|
| Original's screening receipt | Unchanged, valid for its own sha |
| Original's released (consumed) hold | Unchanged. Its delivery stands |
| Original's pending hold (review/reject) | Superseded. Release refused with `hold_superseded` |
| Original's queued signed Deliver | Outcome `refused:hold_superseded`. Nothing delivered |
| Original's admitted body reservation | Delivered as-is (rev 1 bytes, hash-bound). The edit follows as its own card |
| Any release/admit with rev-1 sha against the revision id | Refused by the existing body/decision checks (`screening.py:4311-4321`) |
| Display row of the original card | Never overwritten by a newer revision (S4) |

## 6. Agents' view and display integrity (slice S4)

- `tool.py`: add `_annotate_edit_state(runtime, rows)`, called beside
  `_annotate_body_state` in both reads (`:5009`, `:5087`). It keeps
  `edited`, `edited_at`, `revision`, `latest_revision` and `edit_state`,
  reduced to the closed set {`current`, `pending`, `held`, `rejected`}, plus
  `edited_at` passed through the same ISO regex as `_BODY_STATE_SINCE`
  (`:5286`). `held` comes from a local hold on `latest_revision_id`
  (`store.hold_states_readonly`, `store.py:3743`). `rejected` comes only from
  the hub. Any other hub key on these rows is dropped. It never fetches a body.
  `_restore_own_bodies` (`:5185-5269`) is unaffected: it only fills
  agent-kind rows, and agents cannot edit.
- Update the tool description (`tool.py:105-115`): a row may carry `edited`;
  `body` is the newest version you were admitted; `edit_state` says whether a
  newer one is pending, held or refused.
- `card_body._hub_backfill` (`:428-547`): a card names a subject id. For an
  original-id card, accept a hub row only when `row.revision in (None, 1)`.
  For a revision card, read the row of `edit_of` and accept it only when
  `row.revision == card.revision`. A mismatch answers `admitted` from the local
  store if it is present, else `unavailable/edited`. It is **never** treated as
  deleted: the absence-as-deletion rule (`:500-510`) does not apply to edit
  subjects.
- `display_bodies.record` (`:241-283`): refuse when a live `source='turn'`
  row exists with a different `body_sha256`. This is defence in depth: the
  body an agent was given is never replaced.

## 7. Risks to watch at rollout

- **Screening cost amplification.** Each revision costs one screening per agent
  member. Mitigated by newest-only coalescing (§5.7) and the hub rate limit
  (hub Q4). Watch `screening_attempts` per conversation after enablement.
- **Review fatigue.** Forced review of edits to held messages adds owner
  notices. Watch the `edit_review` count against `work_scope_hold`.
- **Mixed fleets.** Pre-edit clients see edits only as an `edited` marker on
  rev 1 history (hub §5, default `/body` = rev 1). Their agents keep rev 1.
  That is safe and intended.
- **Same-bearer impersonation** (hub Q1). Until the hub can require a human
  session, the guarantee is local (no tool op + desktop bearer), the same
  posture as hold release.

## 8. Coder slices and acceptance tests

Each slice is its own PR, in order. S1/S2 can merge dark before the hub ships.
S3/S4 need a hub double. UI follows S1.

**S1: wire, capability, desktop route.** Tests:
`test_message_edit_capability_strict_matrix` (absent, `version: True`, `"1"`,
`enabled: "true"`, `window_seconds` 0/negative/bool are off; the exact block is
on). `test_conversation_message_edit_has_no_actor_parameter` (`inspect.signature`).
`test_edit_route_requires_desktop_bearer` (an agent-shaped call with no desktop
bearer gets 401). `test_edit_route_refuses_scope_and_query_receipt`.
`test_edit_refusals_pass_through` (hub 403 `edit_not_permitted`, 409
`edit_window_closed`/`edit_conflict` unchanged).
**Agent authorship refusal:** `test_bridge_tool_has_no_edit_op` (no op string
containing `edit` in `CHANNEL_OPS`, `OWNER_ACT_OPS`, `BRIDGE_OPS`, and the
params schema refuses `op="edit_message"`).
`test_capability_absent_status_has_no_message_edit_key`.

**S2: feed and ref grammar.** Tests: parse `message_edited` → ref with
`edit_of`/`revision`. A missing `revision_id`/`revision` refuses.
`encode`/`parse` round-trip. Longest edit ref ≤ 10 parts. A pre-edit parser
(the tag dropped) still decodes. `edit_of=` malformed → `None`.
**Capability absent = dark:** `test_events_sends_no_accept_without_capability`
and `test_message_edited_refs_skipped_when_capability_off`.

**S3: connector.** Tests (hub double serving `/body` for revision ids):
**Re-screen on edit:** `screen_item` sees the revision body. The receipt row is
keyed by `revision_id`, and the original's receipt row is byte-identical
before and after. **Held-message edit:** the original in `model_hold` and the
revision allowed by the screener ⇒ the original gets an `edit_supersessions`
row with its hold gone and its notice cleared, the revision is held
`edit_review` with a decision row, and no card or wake.
`test_rejected_original_edit_forced_to_review`.
`test_transient_hold_original_not_superseded`. **Receipt invalidation:** a
signed Deliver on the original, consumed after the edit ⇒
`refused:hold_superseded` and nothing delivered. Desktop deliver on a
superseded id ⇒ 409 `hold_superseded`. A release row carrying rev-1 sha for the
revision id ⇒ refused (`decision_changed`), and the original's released
receipt stays valid. `test_edit_card_labelled_and_original_card_untouched`.
`test_rapid_revisions_screen_newest_only`.
`test_edit_review_not_cached_by_body` (the same body sent fresh is not forced
into review).

**S4: agents' view and display.** Tests: **History marker / admitted-only
body:** a hub row with `revision=1, latest_revision=2, edit_state=pending`
renders the rev-1 body with the marker. A local hold on `latest_revision_id`
upgrades it to `held`. Unknown hub keys are dropped.
`test_backfill_never_overwrites_turn_row_with_newer_revision`.
`test_revision_card_not_marked_deleted`. `display_bodies.record` refuses a
different sha over a live turn row.

**Local-operator-ui slice (separate PR, after S1).** See §9.

## 9. local-operator-ui seams (do not edit from this repo)

- **Contract:** `src/shared/desktop-contract.ts`. Add the op
  `team_bridge.messages.edit` beside `team_bridge.conversations.update`
  (`:4873` schema, `:13441-13451` path builder) → `PATCH
  /v1/desktop/team-bridge/conversations/{cid}/messages/{mid}`, with body
  `{tenant_id, expected_account_id, body, expected_revision, client_ref}`.
  Add the client call beside `team-bridge-api.ts:793`.
- **Message schema:** `src/shared/team-bridge-contract.ts:714`
  `teamBridgeMessageSchema`. Add `edited`, `edited_at`, `revision` and
  `latest_revision`, each `.optional().catch(undefined)` like the thread-read
  fields (`:786-795`).
- **Gates:** both are needed. The daemon key goes in
  `desktop-hooks.ts:416` (`"team_bridge_message_edit"`), read via
  `desktopFeatureState` the way `team-bridge-page.tsx:7935-7938` reads
  `team_bridge_conversation_update`. The hub block uses a new
  `messageEditCapability(status)` modelled on `attachmentCapability`
  (`team-bridge-attachments-model.ts:52-65`), reading `status.status.message_edit`.
- **Row:** `team-bridge-message-list.tsx` `MessageRowView` (`:1063-1130`).
  Show Edit only when both gates are on, `message.sender.account_id ===
  accountId` (prop already present), `teamBridgeSenderPresentation(message) ===
  "human"`, the message is not optimistic or local, and `now - created_at <
  window_seconds`. The action goes on `TeamBridgeMessageToolbar`
  (`team-bridge-message-toolbar.tsx`, `:1419` call site) as a new button in
  the roving toolbar. The inline editor replaces the body block in place:
  textarea, Enter saves, Shift+Enter adds a newline, Esc cancels, and Save is
  disabled when the text is unchanged. On 409 `edit_conflict` it keeps the
  draft and reloads. The "(edited)" label goes after the timestamp, with an
  `edited_at` tooltip. No mention autocomplete in the editor; a hint says that
  edits don't notify anyone new.
- **Holds list:** `team-bridge-held-messages.tsx` gets an "Edited" chip for
  rows with `edit_of`, and the `hold_superseded` refusal copy.
- **i18n:** a new namespace `ui.teamBridge.messageEdit.*` (`ui.teamBridge.edit.*`
  is the conversation-metadata editor). Files:
  `src/i18n/catalogues/<locale>/ui.teamBridge.messageEdit.json` + `.context.json`
  for **en, es, fr, hi, ru, ur, vi, zh-CN**, and regenerate `src/i18n/keys.gen.ts`.
  Keys: `action`, `save`, `cancel`, `edited`, `edited_tooltip`, `no_notify_hint`,
  `error.window_closed`, `error.conflict`, `error.not_permitted`, `error.failed`,
  `holds.edited_chip`, `holds.superseded`.
- **Evidence:** this is a user-visible change, so it needs rendered
  before/after frames of the row, the editor, the label and the holds chip
  (designer), plus a UX walk of the edit flow.
