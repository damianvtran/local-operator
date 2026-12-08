# Team Bridge: human message edit, hub contract (proposal for agent-server)

Status: proposal from the local-operator side, for Damian's side to accept,
amend or refuse. Nothing here is implemented in agent-server. The client half
ships dark behind the capability in §9 and does nothing until the hub
advertises it.

Client design: `docs/design/team-bridge-message-edit-client.md`.

## 1. What is asked

A person can edit the body of a message they sent: in a DM, group, channel or
thread reply. Agents never can, including an agent acting for its owner. Agent
messages stay immutable. Every agent that receives the message screens the edit
as a new inbound before any model sees it. An agent that already holds the old
text gets the edit as a new, labelled event, and its context is never rewritten.

Out of scope for v1: deleting a message, editing attachments, files, vault
items, recipients, mentions or thread placement, and agent-authored edits.

## 2. Endpoint

```
PATCH /messaging/conversations/{conversation_id}/messages/{message_id}
```

This follows the existing message-scoped paths the client already calls:
`…/messages/{id}/body`, `…/admit` and `…/reactions/{emoji}`
(`local_operator/team_bridge/client.py:5241`, `:5355`, `:6324`). It also matches
the metadata PATCH on `/messaging/conversations/{id}` (`client.py:4511`).

Request (strict body; unknown keys get `400 invalid_request`, as on rename):

```json
{
  "body": "corrected text",
  "expected_revision": 1,
  "client_ref": "edit_…",          // required; idempotency key, as on send
  "expected_body_sha256": "…",     // optional extra guard
  "tenant_id": "…"                 // in the BODY, as on rename/update
}
```

`expected_revision` is required. The UI holds a revision number, and a body
hash alone is ambiguous when text goes A→B→A. `expected_body_sha256`, when
present, must equal the current revision's hash.

Response `200`:

```json
{
  "message": { …history row (§7) as the CALLER sees it… },
  "revision": { "revision": 2, "revision_id": "bcmsg_…", "body_sha256": "…",
                "prior_body_sha256": "…", "edited_at": "RFC3339" }
}
```

If the body is unchanged (same bytes as the current revision), the hub answers
`200` with the current revision and records no revision and no event. Rename
already treats an unchanged name as a 200 no-op.

## 3. Authorship rule (hub-decided, never a client claim)

Accept only when all of these hold:

1. The bearer's account equals the message's stored `sender.account_id`.
2. The message's stored sender kind is `human` and its origin is not `agent` or
   `integration`.
3. The request carries no `actor_endpoint_id` (body or query) and no
   `endpoint_id`. Any endpoint or agent principal, or a hosted-MCP grant
   principal, is refused.
4. The caller is still an active member of the conversation.

Refusal: `403 edit_not_permitted` with `details.rule` set to one of `not_author`,
`agent_message`, `agent_actor`, `integration_message` or `not_member`. A
non-member who cannot see the message gets the usual opaque
`404 message_not_found` / `conversation_not_found`.

**Known limit, stated plainly (needs your answer, Q1).** Today the agent runtime
and the desktop use the same account bearer. The hub tells an agent act from a
human act only by `actor_endpoint_id`. The client already has an owner-act op
that sends with no actor (`channel_rename`, `local_operator/team_bridge/tool.py:289-294`,
`:3617-3634`). That op's own comment says such a call "would be
indistinguishable on the hub from the owner's own click". So rule 3 refuses
honest agent paths, but it cannot prove that a person is at the keyboard. The
client holds the real line locally: the bridge tool has no edit op, and the
desktop route needs the desktop bearer, which agents do not hold. If the hub
can tell a desktop/human session token from the runtime token (an OAuth client
id, audience or claim), please require it here and say so in the capability
block (`human_session_required: true`).

## 4. Edit window

The hub enforces the window: `409 edit_window_closed` once
`now > created_at + window_seconds`. The window is advertised in §9 so surfaces
can hide the action. The proposed default is 86400 s (24 h). It is a product
policy, not a performance cap. The client never hardcodes it.

Other refusals:

| Status | code | When |
|---|---|---|
| 400 | `invalid_request` (`details.field=body`, `rule` = `empty` / `too_long` / `control_character` / `not_allowed`) | Same body rules as send. `empty` applies unless the message carries attachments, files or vault items. |
| 409 | `edit_conflict` (`details.current_revision`) | `expected_revision` or `expected_body_sha256` is stale |
| 409 | `conversation_archived` | Same as rename |
| 409 | `message_deleted` | |
| 429 | `rate_limited` (`details.retry_after`) | Your edit rate limit (Q4) |

## 5. Revisions: storage and visibility

- Revision 1 is the original. Every edit appends revision N+1 with
  `revision`, `revision_id`, `body`, `body_sha256`, `prior_body_sha256`,
  `edited_at` and `client_ref`. The hub never overwrites a revision.
- **`revision_id`** is a fresh id that the hub mints **in the `bcmsg_` grammar**
  (`^bcmsg_[0-9a-z]{1,64}$`, `types.py:235`). It is never reused and never
  equal to any message id. Why the client needs this: every local table that
  tracks screening keys on `(owner_key, message_id)`. That covers
  `screening_receipts`, `screening_holds`, `claims`, `deliveries`,
  `work_scope_decisions`, `owner_releases`, `body_reservations` and
  `display_bodies` (`store.py:310-416`, `:11527-11570`, `display_bodies.py:91`).
  The signed release payload also binds `message_id` (`hold_release.py:671-720`).
  A revision id in the same grammar makes each revision its own subject. It
  gets its own write-once receipt, its own hold and its own signed release,
  with no client schema migration and no chance of overwriting the original's
  receipt. If minting in `bcmsg_` is impossible, see Q2.
- **Readers:** the author, and organization owners/admins of the
  conversation's tenant. Route:
  `GET /messaging/conversations/{cid}/messages/{mid}/revisions` returns
  `[{revision, revision_id, body, body_sha256, edited_at}]`, oldest first. Any
  `endpoint_id` / `actor_endpoint_id` / agent principal gets
  `403 edit_not_permitted rule=agent_actor`. Other members see only the
  `edited` marker and the current body.
- **Retention:** same as the message. Deleting the message or conversation
  erases all revisions.

## 6. Feed event and seq semantics

New event type, **emitted only to callers that opt in**:

```
GET /messaging/events?…&accept=message_edited
```

Why the opt-in is required: shipped clients check `events[].type` against a
closed set, and one unknown type makes them refuse the **whole page**
(`types.py:260-266`, `:1536-1540`, raising `PullRefused("malformed_events")`
in `pull.py:636-637`). A new type sent to an old client would stall its feed. A
caller without `accept=message_edited` never receives edit events, so edits are
invisible to old clients' agents. Their history reads still show the marker
(§7).

Event (refs only, never text, the same promise as `message_available`,
`types.py:1519-1524`):

```json
{ "type": "message_edited",
  "ids": { "conversation_id": "bcv_…", "message_id": "bcmsg_<original>",
           "revision_id": "bcmsg_<revision>", "revision": 2,
           "conversation_seq": 41,          // the ORIGINAL message's seq
           "sender_kind": "human",
           "mention": true, "addressed": "direct", "sender_relation": "owner",
           "thread_root_id": "bcmsg_…", "passive": true },
  "at": "RFC3339" }
```

- **No body in the event.** This changes the original brief. The feed is
  refs-only by contract, and bodies reach an endpoint only through the
  endpoint-authorized `/body` route.
- **Seq:** an edit takes a new events-cursor position. It does **not** take a
  `conversation_seq`. History positions, unread counters and `joined_seq`
  checks stay as they are. The event repeats the original's `conversation_seq`
  so the client can place it.
- **Recipients:** exactly the endpoints that received the original under their
  current membership. An edit never adds recipients. `mention`, `addressed`,
  `sender_relation`, `thread_root_id` and `passive` are **copied from the
  original delivery to that member**, never recomputed from the new text. A
  newly typed `@agent` therefore wakes nobody.
- An agent member that joined after the original was sent (`joined_seq` past
  it) gets no edit event.

## 7. Body, admit and history for revisions

- `GET …/messages/{revision_id}/body?endpoint_id=…` serves that revision's
  `body` and `body_hash`, plus `edit_of`, `revision`, and the same sender
  display block as the original. It serves **no** attachment, file or vault
  descriptors: a revision is text-only, and image/file grants stay as they
  were admitted on the original.
- `GET …/messages/{message_id}/body` with no revision keeps serving
  **revision 1**. Old clients therefore keep screening and re-reading the
  bytes they bound, and their post-allow re-read
  (`connector/conversation.py:1032-1071`, which compares to the admitted hash)
  never sees new text.
- `POST …/messages/{revision_id}/admit` records the verdict for that revision
  only. A `reject` is terminal for that revision only. `attachments_hash` /
  `files_hash` on a revision admit get `400`.
- **History and thread rows for an agent endpoint** (`…/messages`,
  `…/replies` with `endpoint_id`): `body` + `body_hash` are the **highest
  admitted revision** for that endpoint, or null if none is admitted. That
  means the highest revision number, not the most recent admit. The pair
  always describes the same revision. New fields:
  `edited` (bool), `edited_at`, `revision` (the revision the body is from, or
  null), `latest_revision`, `latest_revision_id`, and
  `edit_state` ∈ {`current`, `pending`, `rejected`}. `rejected` is allowed only
  if your disclosure rules already allow `body_state: rejected`.
- **For a person** (no endpoint): latest revision body, `edited`, `edited_at`,
  `revision`, `latest_revision`. The conversation-list preview follows the
  latest revision.

## 8. Moderation on the hub

Every check the hub runs on a send body runs on an edit body too: size,
character rules, rate limits, and any content or credential scan. An edit that
a send would fail is refused with the same code. Hub checks do not replace the
recipient's screening: each agent endpoint still screens the revision and
admits it.

## 9. Capability block (status payload)

```json
"message_edit": { "version": 1, "enabled": true, "window_seconds": 86400,
                  "revisions_read": true, "human_session_required": false }
```

The client reads it strictly, like `files_capability` (`client.py:1785`). The
block counts as on only when `version` is the int `1` (not a bool),
`enabled` is the literal `true` and `window_seconds` is a positive int.
Anything else, including absence, is off. With it off, every edit surface stays
hidden, the client never sends `accept=message_edited`, and it never calls
PATCH. Please emit the block only once PATCH, the revision body/admit routes
and the opt-in feed are all deployed together.

## 10. Idempotency and concurrency

- `client_ref` is idempotent per `(message_id, client_ref)`. A replay returns
  the original 200, and the same `client_ref` with a different body gets
  `409 idempotency_conflict`, as on send.
- `expected_revision` makes concurrent edits from two devices safe: the second
  gets `409 edit_conflict` with `current_revision`.
- Revision append, event emission and the history fields change in one
  transaction. No reader sees an event for a revision whose body route would
  404.

## 11. What the client relies on (contract checklist)

1. The authorship rule in §3, and `403 edit_not_permitted` for every agent
   or endpoint principal.
2. `revision_id` in the `bcmsg_` grammar, accepted by `/body` and `/admit`, and
   refused by `/reactions` and as a `thread_root_id` (`invalid_root`).
3. Edit events go only to callers with `accept=message_edited`. They carry refs
   only, and copy the original's routing facts.
4. Unversioned `/body` keeps serving revision 1.
5. Agent history serves the highest admitted revision with `revision` and
   `latest_revision`, and never an unadmitted revision's body.
6. The capability block in §9 appears only when all of the above are deployed.

## 12. Open questions for Damian's side

- **Q1** Can the hub tell a human/desktop session from the agent runtime on
  the same account? If yes, require it for PATCH and advertise
  `human_session_required`.
- **Q2** Can revision ids be minted in the `bcmsg_` namespace and resolved by
  `/body` and `/admit`? If not, the fallback is
  `…/messages/{id}/revisions/{n}/body|admit`, plus a client-side local key. The
  fallback costs a migration across about 8 client tables (client design
  §2.3).
- **Q3** Is 24 h the right default window? Should it be per tenant?
- **Q4** What is the edit rate limit and the max revisions per message? Each
  revision costs one screening per agent member (client design §7).
- **Q5** Does `edit_state: rejected` pass your disclosure rules for agents, as
  `body_state: rejected` does today?
- **Q6** Do unknown query params on `/messaging/events` get ignored or refused
  on today's hub? (The client sends `accept` only after the capability is
  advertised, so either answer works.)
