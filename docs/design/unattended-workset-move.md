# Unattended working-set move: design note v3 (architect, lopdev)

Base: `origin/main` @ `10edea9a3` (pyproject 0.120.2). Read-only: `git show`, no build, no tests, no
session, grant, approval or anchor touched.
- v1: `f9260d342`. v2: `8e542fd1ee37` (kept beside this file as `design-note.v2.md`).
- v3 answers the reviewer's verdict (`security-verdict.md`, A1-A12) and the manager's 13 binding rulings.

**Status: C4 product RFC with two C5 slices.** HOLD: no implementation, approval, grant or live proof.
The #4403, security and onboarding holds stand. Out of scope: #5080, #4403.

**The promise (ruling 1).** Zero user steps per move after ordinary app setup. *This is not zero
authorization*: an operator still signs one setup consent in the app (§3.2), and nothing moves without
it.

**v1 pilot.**
- **Covered:** a Mac (presence-key operator) as source S → a paired headless node as destination D. The
  moving session asks to move itself, and the move starts on S.
- **Not covered by standing authority:** reverse moves, recall (`--to local`), destination-initiated
  pulls, and every CLI, TUI, desktop or peer request (§3.4).

## 0. Resolution of the reviewer's amendments

Numbering follows `security-verdict.md`. The manager's brief labels some items differently (e.g. "WORKSPACE (A6)"); the ruling column maps them.

| ID | Reviewer ask | What changed in v3 | Where | Ruling |
|---|---|---|---|---|
| A1 | Runtime-minted, one-use intent; CLI, desktop and peer never qualify; frozen `authority_mode`, no legacy branches | Relay-written intent confirmed by the live runtime, consumed at start; every other path gets the attended flow; `authority_mode:"standing"` with no legacy consent field | §3.4, §3.5 | 2 |
| A2 | node2 is file-only, so Claim B; presence anchor required on D; the CLI row is a rig shim; BL-1 is a prerequisite | Claim B stated; product returns BLOCKED `import_not_confirmed`; D requires `presence:true` pinning S's key; BL-1 read-only options | §3.7, §5 | 9, 10 |
| A3 | Durable `pending_restore` hold on every start path at D | Hold in `handoff_guard_refusal` and `spawn_cwd_for_session`; every start site cited | §3.6 | 5 |
| A4 | Own signing domain with a fixed field tuple; deny is the same document; settled in the RFC | `lop-workset-trust-v1\0`, field tuple fixed, one gesture (the `file_device_approval` own-domain precedent) | §3.1, §3.7 | 8 |
| A5 | Bounded, event-driven retry by D; Retry only as a fallback; terminal outcome | Event triggers, a measured cap, the `workset_restore_retry` op, terminal outcome | §3.6 | 6 |
| A6 | D→S restore status; S never reports `completed` early; Retry op specified; nothing stranded | Restore before `done`; `workset_restore_status`; custody vs ready shown separately | §3.6 | 5, 6 |
| A7 | Classifiers run on the immutable snapshot; `inspected` bound to artifact digests | Snapshot-bound classifiers; digest-set and lease-bound fence before any chunk | §3.5, §3.6 | 4 |
| A8 | Keep the existing containment and provenance checks; correct "cannot widen"; the agent is same-uid | Existing checks cited and kept; the Git root is a scoping label, not a perimeter; same-uid and same-upstream limits stated | §1, §3.3 | 3 |
| A9 | Presence check of S's anchor at use; two-sided revoke; D high-water; honest about rollback | Presence at every use on both sides; revoke-pending until D acks; generation, replay and one-use rules; only D's refusal survives an S-side rollback | §3.7 | 7, 8 |
| A10 | Stage on the target's filesystem; define "source unchanged" | Sibling stage dir with a same-device check (else refuse before commit); "unchanged" defined | §3.6 | 4 |
| A11 | 17 missing test cells; fix the node2 fixture expectation | All 17 cells added; the fixture expects BLOCKED on Claim B | §7, §8 | 11, 13 |
| A12 | S6 (formerly PR 2) and BL-1 are C5 | Recorded; the RFC stays C4 | §5, §6 | 10 |

## 1. As found (origin/main)

**The CLI "agent shell" refusal is a hint, not enforcement.**
- `cli.py` refuses with `working_set_unconfirmed`/`agent_shell` at three sites:
  - `:8163-8181` → `:8566-8603`;
  - `:8245-8277` → `:8492-8494`;
  - `:8278-8292`.
- The marker can be unset by any same-user process, and the code calls it "advisory … never a security
  boundary" (`:8454-8463`).
- This design neither relies on the marker nor strengthens it. Attended flows keep exactly today's
  authorization: no stronger, no weaker.

**The owner gate checks a public digest.**
- `_workset_gate_full` (`mobility.py:5119-5226`) compares the request's digest with the current scope
  digest, and nothing more (`:5209`, `:5212`, `:5220`).
- The gate has legacy branches: "files stay" narrowing and carrying on the digest.
- A queued resume reuses the stored consent (`move_queue.py:292-298`).
- The import answer is read as `raw_ws.get("import") is not False` (`mobility.py:6205`).

**Every local client is the same to the relay.**
- The CLI, TUI, desktop route (`desktop_mesh.py:216-264`) and any shell all call `request_move`, which
  mints the request id on the client side (`mobility.py:9380+`).
- The relay's control socket is "key-authenticated (the key lives in the 0600 peers record)"
  (`relay.py:23348-23380`). So any same-user process is a valid control client.
- The queue record carries a free-form `requested_by` (`move_queue.py:243-300`). After a terminal state,
  a new request replaces the record (`:262-270`).

**Restore happens after the move commits (the v1/v2 correction).**
- D sends `done` at `mobility.py:2843-2847`, then runs `restore_arrived` at `:2862-2878`.
- The active-arrival engage at `:2896-2930` ignores `pending_restore`.
- `resume_pending` runs only at relay start (`:9821-9829`; `workset_move.py:2036`).
- `serve_plan` narrows a history-secret worktree to `left_behind` and serves the rest (`:629-730`).
- **Pre-existing defect (attended moves too):** after a failed restore, the conversation can start on D
  in a remapped directory that may not exist, or may be an unrelated older clone.

**Workspace containment and provenance as found (kept as-is, ruling 3).**
- Seeds come in authority order: recorded cwd, then provenance (file-tool writes), then mention
  (`workset.py:688-755`).
- A worktree found only through **mentions is listed, never planned**: not counted, not a digest input,
  never sent (`mention_only`, `:147-160`; filter `:1646-1656`). This corrects the reviewer's row 4(b):
  the widening vector is cwd or provenance, not a mention.
- A cwd is "known" only if it realpaths to an existing directory under home (`_usable_local_dir`,
  `:778-786`).
- A rejected cwd carries no path, repository or bytes and becomes `left_behind` `outside_home` or
  `unsafe_path` (`:1657-1675`).
- A worktree outside home is `left_behind` (`:1523`).
- A tree another live session's cwd sits in is `contended` (`:1676-1692`).
- Symlinked files are not content-read (`:1255-1258`). Submodule and LFS trees are excluded.
- On D, `primary_path_refusal` limits restores to `mesh.move.working_set_roots`
  (`workset_move.py:1240-1255`).

**The engage chokepoints on D.**
- `launch.engage_runtime` (`session/runtime/launch.py:1487`) carries the INV-1 guard: "the SINGLE entry
  point every engage path uses" (`:1544-1583`, calling `placement.handoff_guard_refusal`,
  `placement.py:497`). It is reached from:
  - the arrival engage: `mobility._arrival_engagement` `:2939` → `RelayServer.engage_session`
    `relay.py:12666`;
  - a message wake: `mobile/peer_send.py:2152`, `mobile/attach_client.py:3498`;
  - the desktop: `server/routes/desktop_sessions.py:6386-6408` → `engage_session_client`;
  - a scheduled wake: `wakes/supervisor.py:1526`, `:2192`;
  - a bridge wake: `team_bridge/connector/wake.py:1026`;
  - `sessions resume`: `tools/builtin.py:23649` → peer engage or `sdk.py:1399-1446`;
  - the TUI: `tui/app.py:43458`;
  - a mesh update: `network/meshupdate.py:824`;
  - the owner: `session/owner.py:168`.
- Paths outside `_spawn_runtime` resolve their directory through `cwd_move.spawn_cwd_for_session`
  (`cwd_move.py:535`):
  - `launch.py:1481`;
  - `lop exec` resume: `exec_mode.py:967`;
  - the mobile daemon fork: `mobile/daemon.py:12650`.
- `session_factory.py:5973-5985` also checks `handoff_guard_refusal`.
- At relay restart: `mobility.py:9815-9829` (reconcile plus `resume_pending`).

**The signing precedents.**
- A typed op with its own signing domain: `file_device_approval.DECISION_DOMAIN`
  (`file_device_approval.py:50`).
- An operator-signed multi-use statement whose deny is the same document ("can only reduce"): the
  refresh grant (`operator/verify.py:406-640`, §3.7g; `mesh-refresh-delegation.md` §3.8).
- The anchor is root-owned public data that pins **one** operator key plus certified phones
  (`operator/trust.py:1-40`, `:295-335`).
- `authority_level_load` reports `operator-file-only` when `presence` is false
  (`operator/__init__.py:116-130`).
- The onboarding `anchor` step installs the Mac's own operator anchor on a node through the privileged
  path (`onboard.py:2018-2090`; `mesh-remote-onboarding.md` §3.3 step 7, F4b). Its join step passes an
  already-active member (`onboard.py:1559-1570`).

**node2 (ruling 9).** Per the verdict (row 1b) and ruling 9:
- node2's anchor pins a **file-only** key (`presence:false`). It does not pin the Mac's presence key.
- So any same-user process on node2 can produce a signature that verifies there, and node2's anchor adds
  nothing over its CLI row. **node2 is Claim B.**

## 2. Authority table

| Decision | Who | Per move / standing | Recorded and signed where | Agent alone |
|---|---|---|---|---|
| Trust: S→D for workspaces W | Operator, once (§3.2) | Standing, generation-numbered | Trust statement, domain `lop-workset-trust-v1\0`, signed with S's presence key; held on S and on D | Cannot sign it. Can see BLOCKED and the setup link only |
| D accepts S's files (import) | Same statement, verified by D against **D's presence-backed anchor pinning S's key** | Standing | D's import slot plus the high-water mark; D returns a signed ack to S | Nothing |
| "Move me now" | The moving session's own runtime (tool) | One-use | Relay-written intent, confirmed with the live runtime, consumed at start (§3.4) | Yes: that is the feature |
| Scope of this move | S, computed | Frozen when queued | Queue record (`authority_mode:"standing"`) | Cannot widen through tool, renderer or peer input (§3.3 limits) |
| Custody / single owner | S then D | Per move | Lease epoch, journal, tombstone | None |
| Files ready on D | D | Per move | D's `pending_restore` hold plus the D→S restore status (§3.6) | None |

## 3. Design

### 3.1 Choice

**One trust statement in its own signing domain, made through a typed op on the approvals spine.**
- The op's signing call signs **exactly the statement** in `lop-workset-trust-v1\0`, following the
  `file_device_approval.DECISION_DOMAIN` precedent. That keeps it one gesture and one signature.
- **S and D verify the same bytes.** This is settled here (A4), not in a PR.
- A deny is the same document with `deny:true`, per the refresh-deny precedent.
- Fixed field order:
  - `network_id`, `source_device`, `source_spki_fp`;
  - `dest_device`, `dest_key_fp` (Ed25519), `dest_admission_id`;
  - `workspace_set_digest`;
  - `generation` (a u64, strictly increasing per (S, D));
  - `issued_at`, `deny`.

**Rejected alternatives:**
- A member capability: an unsigned write any same-user process can make.
- The approval decision used as a standing remote statement: the reviewer's row 1c and the repo's own
  §3.8 precedent rule this out.
- A digest passed by the agent.
- Import alone.

### 3.2 One-time setup consent — called-out item (a)

**What the operator signs:** the trust statement above. The card shows plain words: "Let conversations
move from **this Mac** to **node2** with their files for: **local-operator**, **local-operator-ui**".
No paths or remotes are shown.

**Where:**
- Desktop app → Devices → the paired node's settings → one switch plus workspace checkboxes. It is also
  offered as the last step of in-app onboarding.
- The switch files the typed card. **Touch ID on the Mac**, or a phone certified in S's anchor, signs it
  through `/approve-operation` (`file_only_signing=False`, `cli_approvable=False`).

**When and how often:** once per (S, D, workspace set). It is signed again only when the operator changes
the workspace set (a new generation), re-enables after a revoke, or D's key or admission changes. It is
never signed per move.

**Delivery:** S sends the signed statement to D over a mesh op (§3.7). The switch shows "Confirmed by
node2" only after D's signed ack. Until then it shows "Waiting for node2", **never "granted"**.

**Other consents that are not this setup:**
- The BL-1 prerequisite for node2 is its own C5 lane with its own authorization (§5).
- The existing node2 CLI grant counts for nothing (ruling 11).

### 3.3 Workspace scoping: a label, not a perimeter (ruling 3)

**The app sends only opaque ids.** The backend lists candidates it computed itself (this device's
session primaries under home), and the renderer sends back only those ids. The backend binds each id to:
- `primary`: the home-relative realpath of the git common dir;
- `anchor_commit`: a root commit of the default branch;
- optionally the common dir's `st_dev`/`st_ino`, which catches a repository swapped in at the same path.

**A worktree is in scope only if it passes both sets of checks:**
- (i) **every existing check, unchanged** (§1: home realpath, `outside_home`, cwd provenance and
  rejection, mention-only never planned, contended, the symlink rule, submodule/LFS);
- (ii) common dir == `primary`, `anchor_commit` reachable from the snapshot HEAD, and the inode pin if
  set.

**Honest limits.**
- The Git root is a **scoping label, not a security perimeter**.
- The agent **is** a same-user process. Scope holds against tool, renderer and peer *input*. It does not
  hold against filesystem rearrangement:
  - content any same-user process places in an approved repository's worktree travels, checked only by
    the secret classifiers;
  - a clone of the same upstream swapped in at the same path is indistinguishable without the inode pin.
- A shallow clone missing `anchor_commit` → BLOCKED.

### 3.4 Source binding: one-use, runtime-minted intent (A1, ruling 2)

**Minting the intent.**
1. The moving session's tool handler (in the runtime process) mints a nonce `N`. `N` is held **in
   runtime memory**.
2. The handler sends the relay `session_move {standing: {session_id, N}}`.
3. The relay does not trust this frame. It **calls back the live runtime** through the channel it
   already uses for queued moves (`move_queue._find_runtime` `:543`, `_deliver_intent` `:685`). The
   runtime confirms `N` only if its own tool call minted it, in this incarnation, and the call is still
   live.

**The relay writes the queue record** under `lock_for` (`move_queue.py:143`):
- `authority_mode:"standing"`;
- `intent: {session_id, runtime_instance, N, request_id, attempt, dest_device, dest_key_fp}`;
- the frozen scope (§3.5).
- A standing record has **no legacy `working_set` consent field**.

**Consumption.**
- The intent is consumed atomically at the resume-time P1, before the retire (`consumed_at` set under the
  same lock).
- A record that is `failed`, `resumed` or `consumed` never re-arms.
- A replayed `request_id` or `N` is refused. Unlike today's replace-on-terminal (`:262-270`), a new
  standing attempt needs a fresh runtime confirmation.
- A newer runtime incarnation than the recorded one → BLOCKED `intent_stale`.

**What never gets standing authority:** CLI, TUI, the desktop transfer route and peer frames
(prepare/pull). They keep the attended path byte for byte.

**For a standing record, the legacy consent, narrowing and digest-carry branches of `_workset_gate_full`
are unreachable.** Any standing failure ends as `move_blocked`. There is no "files stay" move and no
fallback.

**The residual, stated honestly.** A same-user process could still *ask* the session, through its
control or prompt surface, to move itself. The session's own model then decides, inside the signed
scope.

### 3.5 Frozen at queue vs checked before bytes (A7)

**Frozen in the queue record:**
- the intent;
- the statement `generation` and its digest;
- D's id, key and admission id;
- D's ack generation;
- `workspace_set_digest`;
- the manifest scope digest (strict, carrying files);
- an empty exclusion set;
- the plan's worktree list.

**Free to change until the safe point:** file contents, commits and dirty state inside the frozen
worktrees.

**Checked at resume P1, P3 and the fence:**
- S's statement still verifies;
- S's **current anchor is `presence:true`** (A9 1a);
- the generation is current, and no deny;
- the link's id and key match;
- D's positive import proof equals the stored ack, at the current generation;
- every worktree passes §3.3;
- the scope digest is unchanged;
- D's protocol version.

**The global inspection fence, before any workset chunk:**
- After P4, **every classifier runs on the immutable snapshot objects**: the index and worktree trees and
  the exact bundle range. Never on the live tree.
- That covers secret path and content, history secrets, the size cap, and the left-behind reasons.
- Any hit → BLOCKED. There is no narrowing.
- `inspected` is recorded **bound to the exact artifact-digest set, `lease_epoch` and session**.
  `serve_fetch` serves only digests in that set. Any re-stage invalidates it.

**Per chunk:** statement and generation current, S's anchor still presence-backed, and
`admits_required` true.

### 3.6 Transaction: pre-commit fence and destination admission (A3, A5, A6, A10; rulings 4-6)

**(a) A pre-commit refusal leaves the source unchanged.** "Unchanged" means:
- every worktree's files, index, HEAD and branches are byte-identical;
- the P4 `refs/lop/move/<sid>/*` refs are removed on rollback (the objects may remain until GC);
- the runtime is re-armed, or its one notice is delivered;
- the session is still owned by S.

**W6 (new), stage-restore on D before `ready`:**
- Each worktree is checked out from the verified bundle into a sibling temp dir **on the target's
  filesystem** (`<target parent>/.lop-stage-<sid>-<n>`), with an `st_dev` same-device check. Otherwise
  it refuses before commit.
- Objects go into the primary (cloned if needed, journaled in `cloned.json`).
- Path policy, branch decision, free space and tree-digest verify all run here.
- Rollback removes the stage dirs, `refs/lop/*` and any clone this move made.

**After commit, only a small step remains:** rename, `git worktree repair` and the ref update.

**No `done` before restore (ruling 5).** For a standing move, D runs that step **before** sending
`done`. `done` carries the real outcome, `restored` or `pending_restore`, replacing the order today:
`done` at `mobility.py:2843`, restore at `:2873`.

S and the app show two distinct states:
- **custody transferred**: the tombstone is written;
- **files restored and ready**: only after D says so.

S stays `pending_restore` until D reports.

**(b) Committed but pending restore.**
- **The durable hold:** `network/workset-in/<sid>/pending.json` with `state:"pending_restore"`.
- **Every start path respects it:**
  - `placement.handoff_guard_refusal` (`placement.py:497`) returns a refusal while the hold is set. That
    covers `engage_runtime`'s INV-1 guard (`launch.py:1581`) and every caller listed in §1 (arrival,
    message wake, desktop, scheduled and bridge wakes, `sessions resume`, TUI, mesh update, owner), plus
    `session_factory.py:5985`.
  - `cwd_move.spawn_cwd_for_session` (`cwd_move.py:535`) raises `HandoffRefused` for `lop exec`
    (`exec_mode.py:967`) and the mobile daemon fork (`daemon.py:12650`).
  - At relay restart (`mobility.py:9815-9829`) the hold is read before any engage.
- Verified artifacts and stage dirs are kept. **No work runs in any directory.**

**Status, D→S.** A new `net_session_move {phase:"workset_restore_status", session_id, lease_epoch,
state, reasons}` frame:
- owner-authenticated (the link is the journal's `from_device`);
- idempotent per (session, lease_epoch);
- re-sent until S acks.

**Retry, owned by D's relay: event-driven and bounded.**
- **Triggers:**
  - relay start;
  - a refused start attempt on the held session;
  - S's fallback op;
  - a capped backoff schedule.
- **The cap must be set from a measured distribution, not chosen.** Measure the restore-fault clear time
  on the rig and record n, median and max from `session.workset.restore` rows. Set the cap above the
  observed max. I measured nothing here.
- No polling loop, no dependency install, no work in a wrong directory.

**App Retry is a fallback only.** It uses `net_session_move {phase:"workset_restore_retry", session_id,
lease_epoch}` from S. D accepts it only when the link is the `from_device` of that lease's
`pending.json`.

**The terminal outcome when the cap is spent:**
- the §7.3 alternate sibling path if the cause is an occupied target; else
- `restore_abandoned`: the hold is released, the session starts in D's home (neutral, never the remapped
  path), and one continuation note says the files remain on S (unchanged) and in D's kept artifacts.
- No conversation is stranded, and there is never a false `ready`.

**Notice.** Exactly **one** typed `move_blocked`/`restore_*` session notice and one visible status per
final outcome, deduplicated by (request_id, lease_epoch).

### 3.7 Destination import and revocation (A2, A9; rulings 7-9)

**Install.**
1. S sends the signed statement over `net_workset_trust {statement, signature}`.
2. D accepts it **only if all of these hold**:
   - D's own anchor has `presence:true` and pins S's operator key (or a phone certified under it,
     `verify_device_cert`);
   - the signature verifies in `lop-workset-trust-v1\0`;
   - `source_device` equals the authenticated link peer;
   - the statement's `dest_device`/`dest_key_fp` match D (mismatched owner → refuse);
   - `generation > D.high_water`.
3. D writes its import slot and high-water mark.
4. D returns an **ack** signed with D's mesh Ed25519 key over (statement digest, generation, state,
   source_device, network_id, workspace_set_digest).
5. S stores the ack.

**Positive import proof per move.** D's prepare carries `{import:"granted", generation, ack_digest}`.
S requires it to equal the stored ack. Missing, unknown or stale fails closed. **This applies to
standing moves only**; attended moves keep `:6205`.

**What D re-checks:** its slot and its presence anchor at W1, plan, fetch and restore (the existing
re-read points, `workset_move.py:1206-1260`, `:1765-1790`).

**Revocation is two-sided.**
1. The switch off writes a signed deny on S and sends `{deny}` to D.
2. D raises its high-water mark and acks.
3. The switch shows "Revoked on node2" only after the ack; until then it shows "revoke pending".
- A revocation blocks every **subsequent** use: resume P1, P3, the fence, every chunk, and D's W-steps
  and restore.
- **Bytes already delivered cannot be recalled.** D's discard is cooperation, not enforcement.

**Rollback honesty.** S's files are user-writable. A same-user process on S can restore an older S state,
and the old signature still verifies. **The refusal that survives an S-side rollback is D's:** D's
high-water mark and current generation, plus S's need for D's live proof. Two limits:
- **New gap (§9):** while a revoke is *pending* (D not yet acked), S's local deny is the only fence, and
  an S-side rollback defeats it.
- A same-user rollback **on D** is not defended.

**Replay and generation rules.**
- Statements: only `generation > high_water` is accepted, and a deny at generation g voids all grants
  ≤ g.
- Acks: bound to the generation.
- Intents: one-use (§3.4).

**Claim B (node2).** Without BL-1, D's anchor is file-only, so the product answers BLOCKED
`import_not_confirmed`. It never says "set up". The existing node2 CLI row is a **rig-only shim in one
synthetic cell** (ruling 11).

### 3.8 Missing authority → one BLOCKED receipt (ruling 3 of v2)

`{ok:false, code:"move_blocked", changed:false, reason, setup:{action:"open_device_trust",
pending_card?}}`, where `reason` is one of:
- `trust_not_set_up`, `import_not_confirmed`, `revoked`, `workspace_not_included`, `intent_stale`;
- `excluded:<why>`, which names the file and the remedy;
- `destination_unsupported`.

The agent never files a card. The setup link opens the existing pending card, deduplicated per (S, D),
with a cool-down after a deny. Nothing is queued without authority. There is no silent downgrade.

## 4. Failure matrix

| Case | Stops at | State | Workset bytes | Surfaced |
|---|---|---|---|---|
| No trust / file-only S anchor / file-only D anchor (Claim B) | Tool pre-check, P1 | (a) | 0 | BLOCKED receipt |
| CLI/TUI/desktop/peer under trust | Not standing | attended path | per attended | unchanged |
| Replayed request or intent, older runtime incarnation | Relay intent check, P1 | (a) | 0 | BLOCKED `intent_stale` |
| Revoked while queued | Resume P1 | (a) | 0 | one notice |
| Revoked mid-fetch | Per-chunk check | (a), rollback | chunks before the revoke (not recallable) | one notice |
| Wrong D (id, key, admission), stale ack | P1/P3 | (a) | 0 | BLOCKED |
| Stale scope, new worktree | Resume P1/P3 | (a) | 0 | one notice |
| Old D build or `transfer` false | P1 | (a), never narrowed | 0 | BLOCKED |
| Exclusion, history secret, over cap, TOCTOU write | Snapshot fence | (a) | 0 | BLOCKED naming the file |
| W6 fault, cross-filesystem stage | W6 before `ready` | (a) | staged only, rolled back | one notice |
| Restore fault after commit | Post-commit step | (b): hold, retry, terminal | delivered | status on S and D, one notice |

## 5. Approval class (A12) — called-out item (b)

**The product RFC is C4.** This note is the RFC. It needs CTO (Damian) approval before any slice beyond
docs.
- The change classes are not defined in the repo. I used the operator's policy, with repo precedents:
  - `remote-team-auto-follow.md:93-95` (C4);
  - `mesh-consent-provisioning.md:861-864` (C5);
  - `mesh-refresh-delegation.md:3-4` (C5).

**S6 (D-side statement and wire op) and BL-1 are C5 by precedent.** Each needs security-lead sign-off
before landing:
- S6 adds a new operator-signed authority type verified remotely, plus a wire op that writes D's own
  authority record. Today "no wire op can write another device's copy" (`types.py:100-114`).
- BL-1 changes a node's trust root.

**BL-1 — read-only prerequisite and options (C5, separate lane).**
> Standing import on an existing headless node needs that node's root-owned anchor to pin the Mac's
> presence-backed operator key; node2's pins a file-only key, so it is Claim B. Looking first for an
> existing in-app path: the desktop's device-onboarding approval (`/v1/desktop/approvals/request|probe|
> {id}/run`, typed `device_onboard`) already runs, from the app with a presence-signed card, a privileged
> `anchor` step that installs exactly the Mac's anchor statement (`onboard.py:2018-2090`, F4b triple
> check), and its `join` step passes an already-active member (`onboard.py:1559-1570`); so no new
> general policy-write capability is needed. Options: **(a)** re-run that existing onboarding for node2
> as an already-paired member to install the Mac's presence anchor (needs node2 sudo via the app's
> masked credential prompt, and replaces node2's file-only trust root, so everything node2 currently
> trusts under the old key must first be inventoried read-only); **(b)** extend the anchor format to pin
> a second operator key (a trust-model change, larger, rejected); **(c)** a phone certified under node2's
> file-only key (no stronger than file-only, rejected); **(d)** keep node2 at Claim B (product BLOCKED
> `import_not_confirmed`; the operator's no-step goal is unmet for node2). The paused mesh offload lane
> (owner session 7c8130c573dd, project mesh-remote-offload) has no separate design doc on origin/main
> beyond `move-working-set.md`, which names it as the transfer-primitive owner; this lane neither touches
> nor depends on its paused work. Recommend (a) after the inventory, under its own C5 approval and
> operator authorization; otherwise (d). Nothing here re-anchors, bootstraps, uses sudo, retires a key,
> writes membership or allocates a PR.

**Legacy follow-up (ruling 12), one defensive item, not fixed here:** bind attended working-set consent
to an operator surface instead of a public digest.

## 6. Slices (dependency-ordered; each its own PR; all held)

| # | Slice | Class | Depends on |
|---|---|---|---|
| S1 | Durable `pending_restore` hold in `handoff_guard_refusal` + `spawn_cwd_for_session` (fixes the attended wrong-directory start too) | C2 | — |
| S2 | Restore before `done`; the D→S `workset_restore_status`; S shows custody vs ready | C2 | S1 |
| S3 | Event-driven bounded retry; the `workset_restore_retry` op; terminal outcome; one notice (measure the cap first) | C2 | S2 |
| S4 | W6 same-filesystem stage-restore; source-unchanged rollback | C2 | S1 |
| S5 | Snapshot-bound classifiers; digest-bound `inspected`; global fence | C2 | — |
| S6 | Trust statement domain + typed op + S store + presence-at-use + two-sided revoke + D verifier, high-water, signed ack, `net_workset_trust` | **C5** | RFC, security lead |
| S7 | Runtime-minted one-use intent; `authority_mode` in the queue; standing gate (no legacy branches); positive import proof | C4 | S4, S5, S6 |
| S8 | Agent tool `sessions op=move to=`; BLOCKED receipt | C4 | S7, S3 |
| S9 | UI (local-operator-ui): device-trust switch with labels and ack state, card, BLOCKED link, custody/ready status, Retry | C4 (UI, design/UX/i18n) | S6-S8 |
| BL-1 | node2 anchor (§5) | **C5** | its own approval |
| L-1 | Attended-consent binding | defensive follow-up | — |

S1-S5 are C2 reliability work that also benefits attended moves. Whether they may proceed apart from the
C4 hold is the manager's call (Q1).

## 7. Test matrix (A11, ruling 13)

**Rig.** Two real isolated relays, A (S) and B (D), each with its own HOME/config, exact-PGID reap.
**No operator reply and no terminal.**
- **Synthetic operator-policy setup:** a rig-only shim, not product code. It gives A a synthetic
  presence signer and B a **presence-flagged** synthetic anchor pinning that key.
- **Negative control:** without the shim → BLOCKED `trust_not_set_up`.

**Happy path.**
- A dirty worktree: 1 unpushed commit, staged changes, unstaged changes including a deletion, untracked
  files. The agent edits again after queueing.
- B receives index ≠ worktree ≠ HEAD exactly, final edits included.
- Same session id, one owner, `done` only after restore, cwd retargeted, one note.
- A's worktree is untouched.

**v2 failure cells**, each asserting state (a) or (b), the byte count and one notice:
- revoked while queued, and mid-fetch (no chunk after it);
- wrong key, third relay;
- stale scope;
- old build;
- `.env.local`, history secret, 1 KiB cap, unapproved repository;
- **fault after stage, before commit**;
- **fault at restore**.

**Reviewer cells 1-17:**
1. Another session's CLI `--queue` under trust → attended `working_set_unconfirmed`.
2. Desktop transfer route under trust → same.
3. A replayed request id after `failed` and after `done` → refused.
4. Unsolicited prepare or pull from B → refused, 0 bytes.
5. A's relay restarts mid-queue → resumes; an older-incarnation intent → `intent_stale`.
6. A P1 standing failure with a stored digest present → `move_blocked`, no fallback.
7. Old B with `transfer` false → refused, not narrowed.
8. B's anchor `presence:false` with a valid statement → `import_not_confirmed`.
9. Below-high-water replay → refused; a revoke local to B with a stale ack on A → refused at P1.
10. A's anchor file-only, or a direct-signer mint → refused at use.
11. Case (b) with a message wake, a scheduled wake or `sessions resume` → no start.
12. A transient fault that clears → automatic restore inside the cap, no restart, no click; a permanent
    fault → terminal outcome.
13. A shows `pending_restore` until B reports; A's Retry reaches B.
14. TOCTOU secret write → blocked, and served digests equal inspected digests.
15. Workspace:
    - a worktree outside home → blocked;
    - a symlinked path → blocked;
    - a submodule → blocked;
    - shallow without `anchor_commit` → blocked;
    - a same-upstream clone at the same path → passes (documents the limit), or blocked with the inode
      pin.
16. A cross-filesystem stage → (a), not (b).
17. Attended `--confirm-working-set`/`--yes`/`agent_shell` → byte-identical with trust present.

**Acceptance (ruling 11).** Ship and no-CLI acceptance never use a former CLI grant outside synthetic
isolation. The node2 CLI row may serve as a rig shim in **one** labelled cell only.

## 8. The real fixture — called-out item (c)

**Installed Mac → node2 fixture (preview build), disposable synthetic session, agent tool only.**

**Gates:** RFC approval, S1-S9 merged and installed on both devices, and the one permitted initial trust
setup (§3.2).

**Expectation:**
- **Today (Claim B):** BLOCKED `import_not_confirmed`, source worktree and session kept, one notice, no
  new question to Damian.
- **`resumed` with the files restored** is expected only after BL-1 lands under its own approval.
- Real app onboarding (switch, card, ack on a fresh anchored node) is a separate proof.

## 9. Gaps found along the way, and open questions

**New gaps (not hidden):**
- (G1) The revoke-pending window: until D acks, S's deny is rollback-able by any S same-user process
  (§3.7).
- (G2) The relay's control key sits in a 0600 file, so every same-user process is a control client.
  Standing authority therefore *must* come from the runtime callback (§3.4). A process can still ask the
  session's model to move itself.
- (G3) Pre-existing: attended moves today can start in a wrong or missing directory after a failed
  restore (`mobility.py:2896-2930`). S1 fixes this.
- (G4) Moving the restore before `done` lengthens S's completion watch (`move_bound_s`). The restore
  duration must be measured against that budget.
- (G5) D-side same-user rollback of D's high-water mark is undefended.
- (G6) Correction to the reviewer: mentions never plan a worktree (`workset.py:147-160`). The real vector
  is cwd or provenance.

**Open questions (each with a recommendation):**
- Q1: May the C2 slices S1-S5 proceed ahead of the C4 hold? Recommend yes for S1, which is a live
  attended defect.
- Q2: BL-1 option (a) vs (d)? Recommend (a) after a read-only inventory.
- Q3: Inode pin default on? Recommend on, re-pinned only by re-signing.
- Q4: Terminal neutral-home start vs keeping the hold indefinitely? Recommend neutral home plus a note.
  Indefinite would strand the conversation.
