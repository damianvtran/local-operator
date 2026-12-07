# Desktop held-message batch release

A batch authorizes one explicit selection of held conversation messages, not a future set of holds. Device presence remains per signature: a successful new batch calls the existing operator signer once. It does not install a grant or weaken the operator key. File-only keys retain their existing semantics (no hardware presence); the write itself never delivers a message, calls a hub mutation, or authorizes an agent.

## Desktop handoff

`team_bridge_hold_release: 1` still means the existing list and individual Deliver/Discard routes. Version `2` means those routes plus `POST /v1/desktop/team-bridge/holds/batch`. It depends on both the local writer switch and a compatible active receiver. Read it live before offering the affordance. The POST uses the desktop bearer, the captured signed-in account, and the live committed owner. It takes no query parameters.

```json
{
  "expected_account_id": "acc_example",
  "action": "discard",
  "items": [
    {
      "message_id": "bcmsg_example1",
      "conversation_id": "bcv_example1",
      "body_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    },
    {
      "message_id": "bcmsg_example2",
      "conversation_id": "bcv_example1",
      "hold_receipt": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    }
  ]
}
```

The caller freezes the exact rows shown before confirmation. Each item requires exactly one lowercase hash or discard receipt; a receipt is never valid for Deliver. An item can name another conversation under the same owner. A batch has one action, 1–100 unique IDs (one owner-audit page), and no wildcard. Dismiss all means one Discard of the complete frozen selection, not a server query. If the selection exceeds the cap, do not silently truncate it or split it into signatures. If a request with uncertain outcome could have committed, retry the **same** selection or refresh state, never fan out to v1 or resubmit a subset. The server signs nothing on an exact committed retry while the batch route is available. It refuses overlaps, changed actions, or changed evidence rather than signing a subset.

Success returns `{batch_id, items}` inside the ordinary `result` envelope, with items ordered by message ID. Each item uses the existing single-route receipt; its outcome can advance asynchronously. Validation or stale state refuses the entire batch. `batch_unavailable` is a 409 indicating no new batch write can proceed. The operator's Discard stays local-only under the same rules as a single decision; it is not a promise of sender notification or hub confirmation.

## Storage and rollout

One versioned signature covers owner, enrollment generation, captured account, action, and a canonical sorted manifest. Each entry binds the submitted evidence, the digest of that item's complete single-release signed payload, and the exact decision snapshot. One proof row, all member rows, and any local-terminal audit rows commit together after the route rechecks the OAuth owner and the transaction fences the generation, screening epoch, and member snapshots. No signer or network call runs inside the transaction. Readers verify the batch signature and exact per-item membership; the batch reference is not a legacy signature, and missing or damaged proof fails verification.

The additive reader is always on. The writer is **off by default**. Only explicit `values.team_bridge.hold_release_batch: true` plus a live per-config receiver advertising the reader protocol while holding the existing singleton allows version 2 or new writes. Unknown process/lock evidence is off, including current Windows receiver identity verification. Before activating any store, install and verify a reader-capable rollback build, drain older receiver processes, and keep that reader-capable build as the floor for that store. Disable the switch to roll back writes; existing batch records still verify and settle on reader-capable builds. A pre-reader binary is **not** a supported rollback once batch records exist: it can ignore an unknown Discard and re-drive the hold. No database stamp or legacy row conversion enforces that installation floor.
