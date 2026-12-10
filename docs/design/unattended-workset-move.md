# Unattended working-set move: design note (architect, lopdev)

Base: `origin/main` @ `10edea9a3` (pyproject 0.120.2). Read-only: `git show`, no build, no tests, no
session or grant touched. Project `mesh-unattended-workset-move`. Out of scope: #5080, #4403.

## 1. What refuses today, and the consent model as found

**The refusal is in the CLI, not on the owner.** `consent_declined.reason = "agent_shell"` is produced by
`cli.py` alone, at three sites. Each returns `working_set_unconfirmed` with `changed:false`:

| Site (origin/main) | Trigger |
|---|---|
| `cli.py:8163-8181` → `_sessions_move_agent_digest_declined` `:8566-8603` | `--confirm-working-set <digest>` from an agent shell when the destination-aware preflight shows the plan carries files, or cannot judge it |
| `cli.py:8245-8277` → `_sessions_move_yes_declined` `:8427`, check `:8492-8494` | `--yes` from an agent shell, whatever the plan |
| `cli.py:8278-8292` | y/N prompt in an agent shell when `carries_files` is set (an agent can fake a tty) |

`in_agent_shell()` (`agent_shell.py:194`) reads an environment marker. The code calls it **advisory**
(`cli.py:8454-8463`): "defence in depth, never a security boundary; the receiver's own `workset_import`
grant stays the enforcement point." `_sessions_move_declined` (`:8530-8555`) sets
`operator_confirmation_required` only for `agent_shell` and points at three operator surfaces
(`:8377-8396`): `desktop_move_card`, the operator's own `lop sessions move …`, and `--dry-run`. So today
an agent can move a session only with `--without-working-set`, which leaves the files behind. Carrying the
files always needs a human at the desktop card or a terminal.

**The owner checks a digest, not who sent it.** `_workset_gate_full` (`mobility.py:5119-5226`) refuses
`working_set_unconfirmed` when no `confirm` is given (`:5209`). It refuses `working_set_changed` when the
digest does not match the current scope (`:5212`, with the narrowing rule) and `working_set_over_cap`
when over the cap (`:5220`). The scope digest (design §3.5) "proves nothing about who sends it" and can be
read by any `move`-capable destination. `consent.surface` (`mobility.py:295-303`, `:4793-4826`) is a
claimed token used only to attribute the audit row. The gate runs at three points:
- P1, before the retire (`:6179-6226`). This includes a queued move's resume, which reuses the consent
  stored in the queue record (`move_queue.py:292-298`).
- P3, on the quiet tree (`:6550-6560`).
- A `session.workset.consent` audit row before staging (`:6562-6580`).

**Import is a separate, unsigned grant.** `workset_import` is a member capability that the destination
writes into its own record for the source device (`workset_move.py:103-166`; `types.py`
`SELF_DECIDED_SCOPES`, `relay.set_member_capabilities` `:3137`). It is not implied by `admin`
(`types.py:216-224`). Today it is granted only with `lop network member grant`; no desktop route does it.
It is re-read before W1, each plan, each fetch and the restore (`destination_transfer` `:1206-1260`,
`_import_still_authorised` `:1765-1790`).

**Owner-side egress is bound per move.** `_authorised_journal` (`workset_move.py:573-626`) checks the
authenticated `to_device`, the lease epoch and the binding digest. `_audit_workset_serve` (`:758-800`)
writes the required audit row before any byte, and each chunk re-checks `admits_required` (`:908-960`).

**The agent tool cannot move a session to another device.** `sessions op=move` accepts only `cwd`
(`tools/builtin.py:19486`, `_sessions_move` `:24287`).

**No existing authority proves export:**
- `move`: the `admin` role carries it.
- `unattended`: means "start sessions here".
- `workset_import`: the receiving side's decision.
- `file_device_approval`: dormant, tied to the purpose `future_live_mentioned_file_access`
  (`file_device_approval.py:47-49`).
- Credential inheritance: its scope is a provider login.
- The digest and the surface token: claimed, not verified.

## 2. State and authority table

| Decision | Who decides | Per move or standing | Where it is recorded and signed | Agent alone |
|---|---|---|---|---|
| Destination may receive files (import) | Destination operator | Standing until revoked | Destination's member row `workset_import` (unsigned record write); re-read at W1, plan, fetch and restore | Cannot use it to export. Could self-grant on its own host (pre-existing, §8 Q4) |
| **Source may send files to D (export), new** | Source operator | **Standing until revoked** | Typed approval `workset_export` on the source, signed by the presence-gated operator key (`approvals.sign_decision`) | **Cannot sign. Can file the request card only** |
| Move this session now, at the next safe point | Agent (tool) or a human surface | Per move | Owner's queue record plus an owner-local intent (§3) | Yes. That is the whole point |
| Scope for this move | Owner (computed) | Per move, fixed at enqueue | Digest in the queue record and the consent audit row | Cannot widen it |
| Single owner / handoff | Owner then destination | Per move | Lease epoch, journal, tombstone (`_EXCLUSIVE_MOVE_CAPABILITY` `mobility.py:1639`) | None |

## 3. Design choice

**Recommendation: one new typed approval op, `workset_export`, on the existing approvals spine. The
owner's gate uses it in place of the per-move digest, strictly all-or-nothing.** This mechanism already
signs standing, owner-local authority:
- `approval_ops` registry (`approval_ops.py:1-60`, `_PROVIDERS` `:75`).
- Presence-gated `sign_decision`, verified on every use. The precedents are
  `credentials/inheritance.py` (a permission that lasts "UNTIL REVOKED", where "an agent can ask, and
  cannot approve") and `consent.verified_permission` (`:711`).
- The app already renders typed cards (`mesh-approvals-tray.tsx`) and signs them through
  `/approve-operation`.

So this is a new **scope** on an existing operator-signed mechanism, not a new trust regime. I checked
every existing grant (list at the end of §1); none of their scopes proves export.

Rejected alternatives:
- **A member capability `workset_export`.** It is the smallest code change, but it is an unsigned record
  write that any same-user process, including the agent's shell, can make. It fails "an agent's claim
  cannot stand in".
- **Letting `workset_import` plus `move` suffice.** Explicitly excluded.
- **A digest the agent passes.** Same weakness as today's advisory marker.

**What the approval signs** (the immutable `what` block, digest-bound):
- Source device id and network id.
- Destination device id, its **full Ed25519 key** and its stable admission identity. The network epoch is
  left out on purpose, so an unrelated member removal does not void the approval.
- Purpose `session_move_workset_export` and the policy `strict`.
- `file_only_signing = False`: a machine whose operator key is file-only cannot mint this approval
  (fail closed).

`apply` writes the current state, with a generation, to `<config>/network/workset-export.json`.
Revocation writes a newer, dominant `revoked` generation, the way `file_device_approval` keeps a denial
ahead of a rolled-back file. Revoke needs no signature, because it is the safe direction.

**One-time setup, in the app, with no CLI:**
1. The operator opens the destination's peer card (`mesh-card.tsx`) and switches on "Send working files
   to node2 when a conversation moves there".
2. That files the card; Touch ID (or a paired phone signer, `operator_device_pair`) signs it through
   `/approve-operation`.
3. Switching the toggle off revokes it.

If the agent asks while no approval exists, the tool refuses with `export_not_approved` and files the same
request card, so the next step is one tap in the Approvals tray. Nothing is signed by the agent.

**The agent's request.** `sessions op=move` accepts `to=<device>`, for its **own** session only:
- The tool calls `mobility.request_move(own_id, to, queue=True, standing=True, consent_surface="agent-tool")`.
- The owner relay records an **owner-local intent** for the attempt or request id. The invite's
  `working_set` frame carries `mode:"standing"` only as a correlation marker.
- `_source_prepare` uses standing authority only when the prepare matches an intent this owner created
  locally. A destination-initiated pull can never use it.
- The queue (`move_queue.enqueue` at `mobility.py:6388`) waits for the turn boundary, exactly as with
  `--queue`.

**At enqueue (P1)** the owner:
1. Loads and re-verifies the approval for the **authenticated link peer** (`link.device_id` plus the
   link's key; never a frame field).
2. Computes the manifest.
3. Requires a **whole** carry:
   - `carries_files` is true;
   - no worktree is `left_behind`;
   - `excluded` is empty;
   - `cwd_gap` is false;
   - not `over_cap`;
   - the destination's prepare says `import ≠ false` and version ≥ `WORKSET_TRANSFER_MIN_VERSION`.
4. Stores the scope digest **it computed** in its queue record.

Dependency-tree recipes (#4403) do not count as left-behind work.

**Re-checks after queueing.** The same verification and the whole-carry check run at:
- the resume P1;
- P3 on the quiet tree, where the scope must equal the stored digest, otherwise `working_set_changed`;
- each `serve_plan` (W2), where a history-secret or unscannable hit **refuses** in strict mode instead of
  narrowing (today it narrows, at `workset_move.py:680-730`);
- each `serve_fetch` chunk, beside `admits_required`.

The consent and serve audit rows gain `authority: "standing:<approval_id>@<generation>"`. That is written
evidence, unlike today's claimed surface token.

**Carry and resume.** Unchanged PR B mechanics:
- snapshot (P4), bundle and plan, audit before bytes, fetch;
- commit and tombstone (single owner, the same session id);
- promote, then `restore_arrived`, where the destination re-checks its own import grant;
- the active-arrival engage and one continuation note (`_arrival_active` `mobility.py:5691`,
  `_arrival_resume_note` `:3048`);
- cwd retargeted to the restored worktree (`workset_move._retarget_cwd` `:1792`).

The source worktree is marked, never deleted (§8.6). The CLI's agent-shell refusals stay as they are,
because a digest is still not standing consent.

## 4. Failure semantics: all refuse with `changed:false`, and the session and files stay on the source

| Case | Where it fails | Bytes | Surfaced |
|---|---|---|---|
| No approval / wrong signer / file-only key | Tool pre-check, then P1 (`export_not_approved`) | none | Tool result plus a request card in Approvals |
| Revoked before resume | Resume P1 → queue `failed` | none | Queue record (`move_queue` FAILED detail), desktop queued-move chip, session notice (§8 Q5) |
| Revoked mid-transfer | `serve_plan`/`serve_fetch` re-check → existing pre-commit rollback | only chunks served before the revoke | Same, plus audit |
| Wrong destination (other id, rotated key, inactive or suspect member) | P1 identity binding (`not_authorised`) | none | Tool result or queue |
| Stale scope (new worktree, new exclusion) | Resume P1 / P3 (`working_set_changed`) | none | Same; the agent may ask again |
| Old destination build or no import grant | P1 (`working_set_unattended_blocked`, sub-reason `unsupported_by_peer`/`import_not_granted`). **Never narrowed** | none | Same |
| Old owner relay | Unknown `standing` key → existing `working_set_unconfirmed` | none | Same |
| Exclusions: protected/secret path, history secret, unscannable, over cap, contended, unmerged, LFS, submodule, outside home, cwd gap | Manifest at P1/P3 (`…_blocked` naming the reason); W2 backstop refuses before W3/W4 | **no working-set byte** (a W2 refusal rolls back the session copy staged at steps 7-9) | Same; the attended desktop card stays available |

## 5. Approval class

The change classes are not defined in `AGENTS.md` or `docs/` (I grepped both). The operator's standing
policy defines them: C3/C4 major launches and rare C5 foundational redesigns need initial RFC/CTO
approval; C0-C2 and C7 do not. Repo precedents:
- `mesh-consent-provisioning.md:861-864`: a "foundational security/data change" (the first
  secret-copying code) is C5.
- `remote-team-auto-follow.md:93-95`: a "C4 major trust/lifecycle feature".
- `mesh-credential-lifecycle.md:3`: a C5 authority/data-model hold.

**Verdict: C4.** It is a new standing egress authority that replaces the 2026-11-21 security ruling's
per-move operator consent. That needs initial RFC/CTO approval, with this note as the RFC. It is not C5:
- no new signer, store or transport;
- no change to the trust or data model foundations or to credentials;
- fail-closed by absence of the approval.

It becomes **C5** if any of these is chosen: `file_only_signing=true`, allowing destination-initiated
pulls, or relaxing strict mode so work is left behind. After approval, independent agent review (including
a security-lead pass on PR 1) and required CI are the terminal gates.

## 6. Smallest staged path

1. **PR 1 (core): authority, dormant.**
   - New `network/workset_export.py`: an `ApprovalOp` (`intent`/`disclosure`/`expected`/`apply`),
     `export_authority(root, link) -> Standing|None`, `revoke()`, and the generation file.
   - Register it in `approval_ops._PROVIDERS`; add a kind and subject block in `approvals.KINDS` /
     `_SUBJECT_BLOCKS`.
   - Desktop routes `POST/DELETE /v1/desktop/peers/{device}/workset-export` (file or revoke) and a
     `PeerList` row state.
   - Feature key `session_transfer_standing_export`.
   - No caller consults it yet.
2. **PR 2 (core): owner gate in strict standing mode.**
   - `mobility._consent_frame` gains `mode`.
   - Owner-local intent in `_offload` and the queue record.
   - A `standing` branch in `_workset_gate_full` that never narrows.
   - Re-checks in `_source_prepare` (P1, resume, P3), `workset_move.serve_plan`/`serve_fetch`.
   - Audit fields; `CONSENT_SURFACES += {"agent-tool"}`; the new refusal codes added to
     `WORKSET_REFUSAL_CODES`.
   - Update design §8.2 and §11.
3. **PR 3 (core): agent tool.**
   - `_SESSIONS_OP_FIELDS["move"] += "to"`; a branch in `_sessions_move` that queues the standing
     request.
   - Model-facing results, and the failure notice (§8 Q5).
4. **PR 4 (local-operator-ui):**
   - Peer-card toggle (file, sign, revoke) in `mesh-card.tsx`.
   - `workset_export` card in `mesh-approvals.ts` and the tray.
   - A queued, standing move state in `chat-header-device.tsx`.
   - Gated on the feature key; design and UX review apply.

**Off by default:** no approval exists anywhere until an operator signs one. File-only signing is
refused. Destination-initiated pulls and recalls (`--to local`) never use standing authority in v1.
Strict mode cannot be turned off.

## 7. Test plan

- **Unit (PR 1/2)**, using the synthetic presence-signer seam from `test_file_device_approval.py:118-143`:
  - signing and verification;
  - file-only key refused;
  - revoke dominates a restored older current file;
  - wrong id or key, and an inactive member;
  - a frame-claimed `mode` with no owner intent is refused;
  - each strict sub-reason;
  - W2 history-secret refuses (no narrowing).
- **Real two-relay loopback (design §14.1 rig, isolated HOME/config, exact-PGID reap)**, with no operator
  reply and no terminal:
  1. Setup: one card signed by a **rig-level** presence shim (a harness shim, not product code) and the
     import grant on B.
  2. Synthetic session with cwd in `~/proj/.worktrees/feat`: 1 unpushed commit, staged, unstaged (incl.
     a deletion) and untracked changes.
  3. The agent tool queues the move mid-turn.
  4. Check: index ≠ worktree ≠ HEAD restored exactly on B; same session id; one owner (tombstone on A,
     engaged on B); cwd retargeted; `session.workset.serve` audit seq is before the first chunk; A's
     worktree untouched plus `lop-moved.json`.
- **Negative rows, each asserting zero serve audit rows and an unchanged source:**
  - no approval;
  - revoked between enqueue and resume;
  - third relay C as destination;
  - B's key rotated;
  - new worktree after enqueue (stale);
  - B pinned to an old build or without import;
  - `.env.local`, a history secret and a 1 KiB cap (exclusions).
- **Installed Mac → node2 fixture (preview build):** a disposable synthetic session like 5fb65400303f's
  shape; the agent tool only. Expect `resumed` on node2, the source worktree kept, and no per-move
  question to Damian. The one-time export toggle on the Mac (Touch ID) is the single setup gesture
  (§8 Q1).

## 8. Open questions for the manager, each with a recommendation

1. **Does the Mac fixture's one-time Touch ID setup count as "no new question"?** No existing approval
   proves export, so one signature is unavoidable. **Recommend:** yes. Get it once, in-app, before the
   fixture, and offer the toggle in future pairing flows.
2. **Should standing approvals be limited to particular repos?** **Recommend:** no (device pair only, plus
   the existing cap and strict mode) for non-technical users. Revisit if the security lead asks.
3. **If no approval exists, should the request wait for the card instead of refusing?** **Recommend:**
   refuse and file the card in v1 (no new queue phase); add waiting later if users ask.
4. **In-app import toggle on the destination (`workset_import` is CLI-only today, and the record write is
   unsigned).** **Recommend:** a desktop route for the SELF_DECIDED grant in PR 4. Headless nodes stay on
   the existing grant (already set on node2).
5. **How a failure after queueing reaches the session.** I did not find a session notice for a `failed`
   queue record. **Recommend:** PR 3 verifies, and adds one model-facing notice if none exists.
6. **Headless sources (node2 → Mac).** There is no presence key there, so no standing export.
   **Recommend:** accept this for v1 (attended path); decide later whether a paired-phone signer may sign
   for a headless host.
