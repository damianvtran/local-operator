# Held-message batch release and the shared 15-minute Touch ID window

Held Team Bridge messages can be Delivered or Discarded one at a time or as **one
explicit, frozen selection** of 1–100 items through a single signed batch. On a
Secure Enclave `presence` anchor with `operator.presence_window_s` (default
900 s, hard ceiling 900 s), both paths ride the **same** 15-minute presence
window as session approvals and `bridge_decide` decisions: one Touch ID gesture
mints a `WindowGrant` into `<config>/operator/presence-window.json`, and every
single Deliver/Discard and batch in that fixed window signs with the
non-presence window key with **zero further Touch ID sheets**.

A single Deliver/Discard is expressed as a one-item batch selection
(`[message_id, conversation_id, kind, binding, sha256(payload_for_row(row)),
batch_decision_token(decision)]`, built from the `_prepare_release` decision
snapshot) through the SAME `prepare_batch` → `sign_prepared_batch` →
`commit_batch` engine whenever the host has a Secure Enclave presence window
(`operator.sign.window_signing_available`: darwin, installed SE presence anchor,
effective window > 0) AND the live connector is batch-capable
(`batch_writer_ready`). Its row is therefore a normal verified `batch-v1:` proof
carrying `batch_window_cert`; the HTTP result stays the unchanged single receipt
shape. Everywhere else — an older live connector, `window_s=0`, non-SE,
`file-only`, non-darwin — single Deliver/Discard keeps the unchanged legacy v1
`owner_releases` row signed by the main key, byte-for-byte as before.

A batch is an exact selection the person confirmed, never a wildcard or a server-side
query for "all holds". The write never calls the hub or delivers a message itself: it
records signed local release rows and the connector consumes each verified member
through the unchanged `screening._consume_owner_release` spine.

## Capability and live readiness

- `static_feature_flags()["team_bridge_hold_release"]` stays `1` (the list and v1
  single Deliver/Discard routes).
- `live_feature_flags()` advertises `"team_bridge_hold_batch_release": 1` iff
  `hold_release.batch_writer_ready()` returns `True` (re-read on every call; the
  static and live halves remain disjoint). It is omitted otherwise.
- `batch_writer_ready(config_dir)` is an automatic live readiness gate — there is
  **no manual config switch** (it ALSO gates whether single Deliver/Discard may
  write a window-delegated `batch-v1:` proof instead of the legacy v1 row):
  - If `team_bridge/connector_runtime.json` names a **proven live** receiver for
    this store (`runtime_record._receiver_alive(pid, root) is True`), its recorded
    `version` must parse as strict three-part `X.Y.Z` `>= 0.118.26` (the release
    that shipped the `batch-v1:` reader; pre-releases like `0.118.26rc1` sort before
    `0.118.26` and are refused). Missing, garbled, pre-release or older versions on a
    live receiver → `False`.
    - If a readable record names a receiver with no proven live pid (dead pid, or
    liveness unproven), returns `True`: no legacy binary is running against this
    store and a connector started by this install is reader-capable. If **no** record
    file exists, returns `True`.
    - If a record file **exists** but is corrupt/unreadable/unparseable (or `pid` is
    missing/not an int), returns `False` — a receiver may be live and its build
    could not be proven. I/O or probe errors never raise and fail the same way (`False`
    when a record file exists, `True` when none exists).
- A client that sees neither `team_bridge_hold_batch_release >= 1` nor
  `team_bridge_hold_release >= 2` falls back to the v1 single-item routes. When the
  batch route is offered but readiness turns `False`, it refuses with the existing
  `409` code `state_unavailable` (no new user-facing strings).

## HTTP contract

`POST /v1/desktop/team-bridge/holds/batch` (desktop bearer, `_refuse_write_scope`,
no query parameters, `Cache-Control: private, no-store`):

```json
{
  "expected_account_id": "acc_...",
  "word": "discard",
  "items": [
    {
      "message_id": "bcmsg_...",
      "conversation_id": "bcv_...",
      "decision_token": "decision-v1:<64 lowercase hex>",
      "body_sha256": "<64 lowercase hex>"
    },
    {
      "message_id": "bcmsg_...",
      "conversation_id": "bcv_...",
      "decision_token": "decision-v1:<64 lowercase hex>",
      "hold_receipt": "<64 lowercase hex>"
    }
  ]
}
```

- Strict body (`extra="forbid"`, validated explicitly so every malformed body gets
  HTTP 422 `detail.code == "invalid_request"`): `word` is `"discard"` or `"deliver"`,
  `items` has 1..100 unique `message_id`s (no `all`/wildcard field), each item's
  `decision_token` matches `^decision-v1:[0-9a-f]{64}$`, and each item carries
  **exactly one** of `body_sha256` or `hold_receipt` (64 lowercase hex).
  `hold_receipt` is refused on `word="deliver"`. Mixed `body_sha256` and
  `hold_receipt` items are supported within a single `discard` batch.
- `decision_token` is exposed by `list_holds` on every undecided actionable item
  (`can_discard or can_deliver`), including Discard-only holds whose Deliver window
  has expired or whose Deliver is refused. It is a snapshot identifier, not
  authority: the submitted token must equal `hr.batch_decision_token(decision)`
  for the live decision row AND the item must independently pass the exact same
  release predicates as single-item `decide` (`_prepare_release` is shared by both
  paths, so single and batch eligibility/binding/deadline checks cannot drift).
- Success returns `reply({"batch_id": "<64 hex>", "receipts": [...]})` with one
  unchanged `_receipt(row)` per member in ascending `message_id` order
  (`state` is `"discarded"` or `"released"`, plus `decided_at`, `key_id`,
  `record_digest`, `outcome`).
- Refusals use only existing `_HOLD_REFUSALS` codes (`invalid_request` 422;
  `hold_release_off`, `hold_not_releasable`, `snapshot_stale`, `already_decided`,
  `deliver_expired`, `release_signing_unavailable`, `state_unavailable`,
  `hold_superseded` 409).

## Signing, delegation and deferred verification

- One canonical manifest covers the selection: entries
  `[message_id, conversation_id, kind, binding, sha256(payload_for_row(row)).hexdigest(), batch_decision_token(decision)]`
  with one shared `decided_at` float for the whole batch, strictly sorted by
  `message_id` and serialized with `json.dumps(entries, separators=(",", ":"))`.
- `batch_id` is `hr.batch_selection_id(owner_key, generation, word, selection)`
  over 5-tuples `(message_id, conversation_id, kind, binding, decision_token)` —
  order-independent in the request array, identical to `_batch_member_payload`'s
  recomputation.
- `hr.sign_batch_release` signs `hr.batch_payload(owner_key, generation, account_id,
  word, manifest)` once via `operator.sign.sign_windowed_message(purpose="decide")`.
  It checks `anchor_spki` before loading any key and re-checks the anchor point is
  unchanged after signing.
  - **Warm window**: signs with the non-presence window key (`key_id =
    key_id_for(wspki)`), `window_cert` = the cached `WindowGrant` token. Zero main-key
    calls, zero Touch ID.
  - **Cold window**: single-flight across threads and processes (process lock +
    `fcntl.flock`), signs the `WindowGrant` once with the main anchor key (one Touch
    ID), persists `presence-window.json`, then signs with the window key.
  - **Window disabled / non-SE / `file-only`**: signs with the main key via
    `load_signer` + `sign_message`, `window_cert == ""`, `key_id` = anchor key id.
- `owner_releases.signature` stores `batch-v1:<batch_id>` (a tagged reference, not a
  legacy hex signature) and `key_id` names the key that signed the manifest. The
  `owner_release_batches` table stores `(owner_key, creator_generation, batch_id,
  batch_manifest, batch_signature, batch_window_cert)` — one proof per batch.
  `batch_window_cert` is additive (`_WORK_SCOPE_ADDED` with default `''`); `_read_release_batch`
  and `_attach_release_proof` attach it on every store release read
  (`owner_release`, `_verified_release`, `owner_release_history`, `_work_scope_rows`
  with `release_proof=True`), so `screening.py` and connector checks automatically
  verify with the delegation in hand.

### `verify_row` for window-delegated batches

For non-batch rows `verify_row` is byte-for-byte unchanged. For `is_batch_release(row)`:

1. `_batch_member_payload(row)` must return non-`None` (canonical manifest, strict
   ascending unique ids, per-entry grammar, `kind == "hold_receipt"` only on
   `discard`, exact membership and `binding == row["body_sha256"]` for body items,
   `digest == sha256(payload_for_row(row)).hexdigest()`, and
   `row["signature"] == "batch-v1:" + batch_selection_id(...)`).
2. `batch_window_cert == ""` (or absent): `row["key_id"] == key_id_for(spki)` and
   `verify_signature(spki, payload, bytes.fromhex(row["batch_signature"]))`.
3. `batch_window_cert` non-empty: verified via `read_verified_window_grant(token,
   anchor_spki=spki)` (`operator/verify.py`, shared crypto with `verify_window_grant`):
   bounded length, exactly one `.`, `WINDOW_DOMAIN` domain tag, `read_window_grant`
   strict shape checks, `grant.anchor_key_id == key_id_for(spki)`,
   `0 < ttl = not_after - issued_at <= PRESENCE_WINDOW_S` (900 s hard ceiling —
   never `ttl <= 0` or > 900 s), and the anchor's signature over the **exact decoded
   grant payload bytes**.
   - It deliberately does **not** require `now <= grant.not_after` at verification
     time: the connector consumes asynchronously and may settle a batch after the
     15-minute window has ended.
   - Instead, `decided_at` is bound cryptographically (it is hashed into
     `payload_for_row(row)` whose digest is an entry of the signed manifest) and must
     satisfy **`grant.issued_at <= float(decided_at) <= grant.not_after` with ZERO
     slack on either end** and be finite. There is no clock-truncation slack because
     the writer resolves the window grant **before** reading `decided_at` (see below).
     Both bounds are enforced at commit time via `hr.verify_row` inside the write
     transaction.
   - `row["key_id"] == key_id_for(grant.spki)` and the batch signature verifies under
     `grant.spki` over `payload`.
   - Non-string `batch_window_cert` (other than absent/`None`), wrong anchor, forged
     grant, non-finite `decided_at` or out-of-window `decided_at` all fail closed to
     `False` without raising.
4. `release_matches_decision` continues to require `decision["eligible"]` truthy,
   `_BOUND_FIELDS` equality, categories, trusted provenance, and the member's exact
   `batch_decision_token` in the manifest. Review codes (including
   `write_once_conflict` and Discard-only decisions) are stored with `eligible = 1`
   on every decision `discard_reviewable` offers, so no `eligible` rule was weakened.

## Pre-sign checks, post-sign fences and atomic commit

- Single Deliver/Discard on a window host with a batch-capable connector calls
  the same engine with a one-item selection after all of `decide`'s own
  pre-sign checks (`_prepare_release`, edit supersession, existing-row
  idempotency) pass: `prepare_batch` → `sign_prepared_batch` → `_commit_signed_batch`.
  The single route response is still the unchanged `_receipt(row)` dict
  (`message_id`, `state`, `decided_at`, `key_id`, `record_digest`, `outcome`);
  idempotency (`already_decided`/same-word replay), local-terminal outcomes and
  audit rows, hold wake-up and closed refusal codes are unchanged.

- Service flow (`prepare_batch` → `sign_prepared_batch` → `commit_batch` in
  `desktop_team_bridge_holds.py`, run via `asyncio.to_thread` in the route):
  - `prepare_batch` runs **all** pre-sign checks before any key is touched:
    readiness, grammar, `any_enabled`, overlap check (any existing `owner_release`
    outside an exact committed retry → `already_decided`), `edit_supersession`,
    shared `_prepare_release` predicates, exact `decision_token` match
    (`snapshot_stale` on mismatch), and a pre-sign `release_matches_decision`
    self-check on each candidate member and a pre-prompt `anchor_spki` presence check.
  - **Exact committed retry**: if `has_owner_release_batch(owner, batch_id)` and
    every member row exists with the `batch-v1:<batch_id>` marker and passes
    `hr.verify_row`, return its receipts **without signing or prompting**. If the
    batch proof row exists but member rows are missing or fail verification,
    refuse `state_unavailable` (409).
    - **`sign_prepared_batch` resolves the window BEFORE reading `decided_at`**:
    after all pre-sign refusals pass (and the committed-retry fast path has not
    matched), it calls `operator.sign.ensure_window_grant(purpose="decide")` —
    sharing ONE warm/lock-protected single-flight mint implementation
    (`_resolve_window_token`) with `sign_windowed_message` and `sign_challenge`.
    A warm shared window (from any approval or earlier batch) returns instantly
    with 0 main-key gestures; a cold window pays ONE Touch ID to mint into
    `operator/presence-window.json`. Only AFTER the grant exists does it read one
    shared `now = time.time()` (re-resolving once via `ensure_window_grant` if
    outside `[issued_at, not_after - 5s]`), rebinds every member's `decided_at`
    (and `local_reason`, which depends on `now` vs `deliver_until`) and manifest
    entry digests, and signs the manifest ONCE with the already-warm non-presence
    window key (`sign_window_grant_message` — never re-prompting the main key;
    falling back through `sign_windowed_message` under lock if the window key is
    purged/unusable, returning the fresh `window_cert`). Hosts where
    `ensure_window_grant` returns `None` (`window_s=0` / non-SE / `file-only`)
    sign once on the main key with `window_cert == ""`.
    Because `decided_at` is read AFTER the grant exists, scheduling/lock delays
    before mint and concurrent approvals warming the shared cache can never leave
    `decided_at < issued_at`.
  - The route resolves the captured account via `_hold_owner` before preparation,
    and re-resolves it after `sign_prepared_batch` (and on the retry path) before
    `commit_batch` — an account switch during a Touch ID prompt refuses
    `snapshot_stale` with nothing written.
- `Store.record_owner_release_batch` opens **one** `BEGIN IMMEDIATE` transaction
  (`_require_live`, `_ensure_work_scope_tables`) and under that lock re-checks:
  batch not already committed, `screening_policy` epoch unchanged, no existing
  `owner_releases` overlap, exact `work_scope_decisions` row equality with the
  pre-sign snapshot (`dict(current) == snapshot`), no `edit_supersessions` row,
  matching live hold row (`_screening_hold_row` code and `created_at`),
  `hr.release_matches_decision`, `hr.enabled_for`, Deliver window and
  `deliver_refused`, receipt-expiry safety, write-once conflict head still
  supersedable, local-terminal audit uniqueness, and **`hr.verify_row` True** on the
  complete proof row.
- Only after all members pass does it insert the single `owner_release_batches` row
  (explicit column list, including `batch_window_cert`) and all `owner_releases`
  rows, writing per-item local-terminal outcomes and audit rows plus parking holds
  (`_park_holds_for_message_in_tx`) under the exact same `settle_locally` rules as
  single `decide` (`word == "discard"` and (`hold_code in LOCAL_DISCARD_HOLD_CODES`
  or (`hold_receipt` binding past `deliver_until`)), with the same closed `reason`
  strings) and `_rearm_write_once_conflict` for Deliver.
- Any refusal or SQLite error rolls back the entire transaction — proof, members and
  audits together. All `sqlite3.Error` subclasses (`IntegrityError` as well as
  `OperationalError` lock/busy or mid-write I/O failures) are converted to
  `StoreRefused("state_unavailable", ...)` after rollback (mapped to existing closed
  code `state_unavailable`, HTTP 409) so the caller never sees a raw 500 or a
  partial batch.
  After commit, non-local-terminal items are made due via
  `store.make_message_hold_due` best-effort outside the write lock, and closed-code
  `log_release` lines are emitted (no body, id or hash).

## Rollback and operational notes

Once batch proofs exist for a store, a binary older than `0.118.26` cannot verify
`batch-v1:` markers; keep the rollback floor at `>= 0.118.26` for stores that have
recorded batches. Existing `batch_window_cert == ""` proofs verify on the reader-only
build (`0.118.26`+), and turning off new writes (`batch_writer_ready` → `False` or
`team_bridge.hold_release` off) never invalidates already-recorded verified proofs
when a verified Discard is consumed with the setting off.
