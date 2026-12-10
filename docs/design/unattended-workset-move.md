# Unattended working-set move: design note v2 (architect, lopdev)

Base: `origin/main` @ `10edea9a3` (pyproject 0.120.2). Read-only: `git show`, no build, no tests, no
session, grant or approval touched. Project `mesh-unattended-workset-move`. v1 is on
`docs/unattended-workset-move-note` @ `f9260d342`. This v2 folds in the manager's six rulings.
**Status: C4 initial RFC. It is not a go for code.** Out of scope: #5080, #4403.

**v1 pilot scope:**
- **Covered:** Mac (presence-key operator) as source → a paired headless node as destination, moving
  the agent's own session, started on the source.
- **Not covered by standing authority:** reverse moves (headless source), recall (`--to local`) and
  destination-initiated pulls. Each needs its own legitimate signer path first (§3.6).

## 1. As found

**The `agent_shell` refusal is a CLI hint, not enforcement.** `cli.py` produces
`working_set_unconfirmed` (`changed:false`, `consent_declined.reason="agent_shell"`) at three sites:
- `:8163-8181` → `_sessions_move_agent_digest_declined` `:8566-8603` (`--confirm-working-set`);
- `:8245-8277` → `_sessions_move_yes_declined` `:8492-8494` (`--yes`);
- `:8278-8292` (the tty prompt).

`in_agent_shell()` (`agent_shell.py:194`) reads an environment marker that any same-user process can
unset. The code itself calls it "advisory … never a security boundary" (`cli.py:8454-8463`). This design
neither relies on it nor strengthens it. **Old attended flows gain no stronger authorization from this
work.**

**The owner checks a digest, not who sent it.** `_workset_gate_full` (`mobility.py:5119-5226`) does
digest equality only (`:5209`, `:5212`, `:5220`). The scope digest is readable by any `move`-capable
peer and "proves nothing about who sends it" (design §3.5). `consent.surface` is a claimed audit token
(`mobility.py:295-303`). The gate runs at:
- P1, before the retire (`:6179-6226`), including a queued resume that reuses the stored consent
  (`move_queue.py:292-298`);
- P3 (`:6550`);
- the consent audit row (`:6562-6580`).

**The owner accepts a missing import answer as "yes".** It treats the destination's import answer as
`raw_ws.get("import") is not False` (`mobility.py:6205`), so an absent answer counts as importable.

**Import is a member-row capability.** `workset_import` is a `SELF_DECIDED_SCOPES` member capability
that the destination writes into its own record (`workset_move.py:103-166`; `types.py:216-224`). It is
granted by CLI only, unsigned. The destination re-reads it at W1, plan, fetch and restore
(`destination_transfer` `:1206`, `_import_still_authorised` `:1765-1790`).

**The transaction gap, which corrects v1:**
- W1-W5 (fetch and bundle verify into staging) run before commit.
- `restore_arrived` runs **after `done`/commit** (`mobility.py:2862-2878`; design `move-working-set.md`
  §4 phase 4, lines 382-390).
- A restore failure becomes `pending_restore`, and **the engage still runs**: the active-arrival engage
  at `:2896-2930` does not check it.
- `serve_plan` *narrows* a history-secret worktree to `left_behind` and serves the rest
  (`workset_move.py:629-730`).
- So "every failure is `changed:false`" was false in v1.

**Existing signed machinery this design reuses:**
- **Approvals spine.** Typed ops (`approval_ops.py:1-60`, `_PROVIDERS` `:75`), presence-gated
  `approvals.sign_decision` (`:1131`), re-verified per use (`verify_for_run` `:2235`).
- **Standing-permission precedent.** `credentials/inheritance.py` ("UNTIL REVOKED"; an agent may ask but
  not approve).
- **Root-owned operator anchor** (`operator/trust.py:1-40`). Installed on a node by the onboarding
  runner's `anchor` step (`onboard.py:27,2018-2090`; needs sudo, `:1449`).
- **Operator-signed statements verified by a node against that anchor.** The refresh-delegation
  statement and its signed deny "can only reduce" (`operator/verify.py:406-470,591-640`).
- **Onboarding `grants` step.** Runs `lop network member grant … approve unattended` on the node over
  SSH from the signed `device_onboard` card (`onboard.py:2168-2230`; `what.grant`
  `onboard_approvals.py:558`).

**No existing grant's scope proves export:**
- `move`: the `admin` role carries it.
- `unattended`: means "start sessions here".
- `workset_import`: the receiving side's decision.
- `file_device_approval`: dormant and purpose-bound.
- Inheritance: a login.
- The node2 import "yes" is a destination grant, not a source export.

## 2. Authority table

| Decision | Signer / decider | Per move or standing | Recorded where | Agent alone |
|---|---|---|---|---|
| **Move trust: source S → peer D, workspaces W** (one switch, one card) | S's operator, presence key (Touch ID) or certified phone (`verify_device_cert`). File-only keys refused | Standing until revoked | Typed approval `workset_move_trust` on S (signed `what`); applied slot with a generation on S | Cannot sign or file. Gets BLOCKED plus a setup pointer |
| **D accepts S's files for W** (headless import) | The same signature, verified **by D** against D's installed anchor | Standing until revoked | D's own record: `workset_import` row **plus** a signed-statement slot; D's Ed25519-signed ack stored on S | None |
| Revoke either half | S's operator (app switch off) or D locally | Immediate, dominant generation | Deny generation on S; deny statement to D plus ack | None |
| Move this session now | Agent tool (own session) or an attended surface | Per move | Owner-local intent plus queue record (§3.3) | Yes, the request only |
| Scope of this move | Owner computes it at queue time | Per move, frozen | Queue record (§3.4) | Cannot widen it |
| Single owner / handoff | Owner, then D | Per move | Lease epoch, journal, tombstone (`mobility.py:1639`) | None |

## 3. Design

### 3.1 Choice

**One typed approval op, `workset_move_trust`, on the existing approvals spine.**
- One presence signature on the source authorizes **both** halves:
  - S's export, checked by S's owner gate;
  - D's import, verified on D against its root-pinned anchor and acknowledged durably.
- The per-move digest stays a **scope binder**, never authority.
- Standing moves are strict: all files or nothing.

**Rejected alternatives:**
- **Member capability `workset_export`.** Unsigned and agent-writable.
- **`workset_import` + `move` as export.** Ruled out.
- **An agent-passed digest.** Public.
- **A device-wide grant.** Ruling 2.
- **SSH-only onboarding `grants`.** It cannot revoke after onboarding, and it never reaches
  already-paired nodes.

### 3.2 One-time setup, in the app (ruling 1)

The setup lives in **Device settings for an already-paired device** (`mesh-card.tsx` peer card). The same
control is offered as the last step of trusted-device onboarding.

1. The operator turns on "Let conversations move to **node2** with their files", then ticks workspaces
   by plain label ("local-operator", "local-operator-ui"). The app shows no git remotes and no paths.
2. The backend files one `workset_move_trust` card. It is signed once through the existing
   `/approve-operation` route (Touch ID, or the paired phone).
3. `apply`:
   - writes S's slot;
   - sends the signed record to D over a new mesh op `net_workset_trust {grant}`;
   - stores D's signed ack.
   The switch reads "On: node2 confirmed at 14:02" only once that ack is held. Until then it reads
   "Waiting for node2", never "granted".
4. Turning it off writes S's deny generation and sends `{revoke}`. S's export authority ends at once,
   whatever D answers. D's import ends when D acks.

**During an authorized move there is no prompt, click or terminal.**

### 3.3 Workspace identity the agent cannot widen (ruling 2)

**What the app shows and sends.** The backend offers candidate workspaces it computed itself: the primary
repositories of this device's sessions, under `mesh.move.working_set_roots`. Each is an opaque
`workspace_id` with a label. The renderer sends only ids it was given. The backend resolves each id
again from its own data when filing. So a renderer flag, name, path or URL cannot add a repository.

**What the card signs**, per workspace:
- `primary` = the home-relative realpath of the repository's git common dir;
- `anchor_commit` = a root commit (`rev-list --max-parents=0`) of the default branch at approval time;
- the label, for display only.

**What a worktree must satisfy, checked by the gate and by D:**
1. Its `git rev-parse --git-common-dir` realpath equals the signed `primary`.
2. `anchor_commit` exists in that repository.
3. `anchor_commit` is an ancestor of the snapshot HEAD.

**Why this cannot be widened:**
- The remote URL, repository name and path arguments are never consulted for authority.
- A different repository, or a fork at another path, fails check 1.
- A repository swapped in at the same path fails check 2.
- An orphan or unrelated-history branch fails check 3, and the move is **blocked**, not widened.
- New worktrees *of an approved repository* are in scope by design.

Same-user filesystem tampering is outside the existing threat model (`approval_ops.py:28-31`;
`file_device_approval.py` "not protection against … same OS account").

### 3.4 Request, queue and what is frozen (rulings 2 and 3)

**The request.** `sessions op=move to=<device>` (adds `to` to `tools/builtin.py:19486`) applies to the
calling session only. It queues through `request_move(queue=True)`. The owner records an
**owner-local intent** (attempt plus request id). A peer frame can echo it but never create it, so
standing authority never applies to a pull.

**Pre-checks on the source, before queueing:**
- trust slot valid for D;
- D's ack held and current;
- every manifest worktree inside W;
- destination build and probe OK.

**On any failure there is one BLOCKED receipt, and nothing queues:**
- The receipt is `{ok:false, code:"move_blocked", changed:false, blocked:{reason, device, workspaces,
  setup_action}}`.
- `reason` is one of: `trust_not_set_up`, `import_not_confirmed`, `workspace_not_included`,
  `trust_revoked`, `destination_outdated`, `excluded:<why>`, `over_cap`.
- `setup_action` deep-links to Device settings, or to the **existing** pending card (one per
  (S, D), deduplicated).
- The tool never files cards, so autonomous retries cause no approval spam.
- It never says "granted".

**Frozen at queue time** (written by the owner into the queue record):
- trust approval id, generation and `what` digest;
- D's device id, full Ed25519 key, admission identity and import-ack generation;
- the workspace ids;
- the strict scope digest (`carries_files:true`, the per-worktree rows (path, primary, branch,
  workspace), and an exclusion set that must be **empty**);
- the session id and request id.

**Allowed to change before the safe point:** file contents, staged, unstaged and untracked state, and
commits on the frozen branches. These are the ordinary in-scope final edits. Size is not frozen; it is
re-measured.

**Re-checked before egress** (resume P1, P3 on the quiet tree, the global fence, every chunk):
- trust signature, and generation not revoked;
- link id and key equal the frozen ones;
- D's prepare carries **affirmative** import proof `{granted:true, generation:g, ack_digest}` equal to
  the stored ack;
- every worktree passes §3.3;
- the recomputed scope digest equals the frozen one;
- exclusions and history scan are clean;
- size is under the cap;
- D's build is at or above `WORKSET_TRANSFER_MIN_VERSION`.

Any mismatch refuses. A move is **never retried with a widened scope**.

### 3.5 Transaction: a pre-commit fence (ruling 5)

**Owner, global inspection.** In strict mode `serve_plan` plans **all** worktrees in one call. If any
is left behind, unscannable or over the cap, it **refuses**; there is no narrowing. Only then does it
journal `inspected:true`. `serve_fetch` serves no chunk unless the journal holds `inspected:true` for
the whole set. After that come the existing required audit (before bytes) and the per-chunk re-check
(`workset_move.py:758-960`), now including trust generation.

**Destination, a new W6 "stage restore" before `ready`.** For every worktree:
- materialize the snapshot index and worktree into `staging/<sid>.workset/trees/<n>`;
- verify the tree digests;
- check target-path policy and conflicts (§7.3), the branch decision (§5.2), free space, and
  affirmative import.

Any failure goes to the existing rollback (`_roll_back_destination`). That is **case (a): a pre-commit
refusal, with the source unchanged** (journal released, session still owned by S, worktrees untouched).

**After commit**, only registration remains: rename each staged tree into place, then
`git worktree repair`, plus the ref update.

**Case (b): committed but pending restore.** The rename or registration failed:
- the session is on D (same id, single owner);
- the verified artifacts and staged trees are kept;
- **the engage is suppressed**, and the cwd is not retargeted, so nothing runs in a wrong or empty
  directory;
- the app shows the status "Files arriving on node2";
- `resume_pending` (`workset_move.py:2036`) retries idempotently at relay start and on an in-app
  "Retry" action (a desktop route, not a terminal);
- when restore succeeds: retarget, engage, continuation note;
- a permanent conflict ends in an app-visible outcome: restored to the §7.3 alternate sibling path,
  with that path reported;
- the source worktree is still intact and marked (§8.6), so nothing is lost and nothing is falsely
  reported as successful.

**Revocation.** No chunk is served after the revoke is observed. **Bytes already served cannot be
recalled.** D discards its staging on rollback, but that is D's cooperation, not a guarantee.

**Dependencies.** `node_modules` and similar trees stay classified as dependency `left_behind` with
recipes (`workset.py:1385`). They are honestly labelled "rebuildable, not carried". Nothing is ever
installed implicitly, and they do not block strict mode because they are not work.

**One final notice.** A queued move that ends in refusal sends **exactly one** typed session notice,
`move_blocked` (deduplicated by request id), plus the desktop status. The queue record ends `failed`
with that sentence.

### 3.6 Headless destination import (ruling 4)

**The path** (Device settings, the same card as §3.2):
1. S sends `net_workset_trust {action:"grant", record}`. The record is the signed approval record:
   `what` plus the `APPROVAL_DOMAIN` decision signature.
2. D verifies:
   - the signature against **its own root-pinned anchor** (or a device certificate under it);
   - `kind == workset_move_trust`;
   - `what.destination == D's own id and key`;
   - `what.source == the authenticated link`;
   - the network and a monotone generation.
3. D writes, in its own record, a statement slot plus the `workset_import` row for S, scoped to W.
4. D returns a **durable ack** signed with D's mesh Ed25519 key over (statement digest, generation,
   state). S stores the ack.
5. Revoke works the same way: a `{revoke, generation}` frame from the authenticated S, or D's own
   local revoke. It can only reduce, following the refresh-deny precedent.
6. At move time:
   - D's `import_authority` for **standing** moves requires the statement slot, not only the row;
   - S requires D's prepare proof to equal the stored ack;
   - a missing, unknown or stale proof fails closed.

**Who signs and why.** The operator whose key D pinned at onboarding. The import decision is D's
operator's own decision (`SELF_DECIDED_SCOPES`). D accepts it only from the key it already trusts for
operator authority. Mesh `admin` cannot do this: no wire op writes another device's record
(`types.py:100-114`). The new op is bounded to this one scope for the signer-named source.

**Missing prerequisite and split claim.** The path needs **D to hold an installed operator anchor**.
The onboarding `anchor` step needs sudo (`onboard.py:1449`). I could not check node2.
- **Claim A** (onboarding-grade import) holds only for anchored nodes.
- If node2 has no anchor, node2 falls under **Claim B**: its existing CLI grant may stand in for ONE
  isolated test cell (marked "not onboarding proof"). App setup then reports `import_not_confirmed`
  until node2 is anchored through the app's onboarding.
- Evidence to settle it: a read-only `lop operator status` on node2.

## 4. Failure matrix (where it stops, bytes, what the user sees)

| Case | Stops at | State | WS bytes | Surfaced |
|---|---|---|---|---|
| No trust, not confirmed, workspace not included | Tool pre-check | (a) | 0 | BLOCKED receipt plus setup action |
| Revoked while queued | Resume P1 | (a) | 0 | One notice; queue `failed` |
| Revoked mid-fetch | Per-chunk re-check → rollback | (a) | Bytes already served, not recallable | Notice plus audit |
| Wrong destination (id or key, inactive, suspect) | P1 identity | (a) | 0 | BLOCKED |
| Stale scope (new worktree or exclusion) | Resume P1 / P3 | (a) | 0 | Notice (`working_set_changed`) |
| Old destination, unknown or stale import proof | P1 (affirmative check) | (a) | 0 | BLOCKED (`destination_outdated` / `import_not_confirmed`) |
| Exclusions (secret path, history, unscannable, over cap, contended, unmerged, LFS, submodule, outside home, cwd gap) | P1/P3; W2 global fence backstop | (a) | 0 | BLOCKED / notice naming the reason |
| Failure after stage, before commit (W6) | Destination rollback | (a) | Fetched, then discarded | Notice |
| Failure at restore (after commit) | Registration | (b) | Delivered and kept | "Files arriving", Retry, alternate-path outcome; no engage |

## 5. Approval class

The change classes are defined by the operator's standing policy, not in `AGENTS.md` or `docs/`. Repo
precedents:
- `remote-team-auto-follow.md:93-95`: C4 trust/lifecycle.
- `mesh-consent-provisioning.md:861-864`: C5 for the first secret copying.
- `mesh-refresh-delegation.md:3-4`: an operator-signed statement verified on a node is "C5-scoped".

**Verdict: C4 initial RFC, with a security-lead sign-off gate on PR 2** (the new mesh op and
node-applied statement) before it lands.

**Why it stays C4:**
- no new signer, anchor, store or transport;
- it reuses the approvals spine and the anchor model;
- it moves no credentials;
- it is fail-closed by absence.

**When it escalates to C5:** if that reviewer rules the remote trust write foundational. Then only
PR 2 escalates, and the release claim splits: Claim B ships without onboarding-grade import. It also
escalates if anyone proposes file-only signing, pulls or recall, or non-strict carrying.

## 6. Staged PR path

1. **PR 1, trust card (core, dormant).**
   - `network/workset_trust.py`: `ApprovalOp` (`intent`/`disclosure`/`expected`/`apply`), with
     `file_only_signing=False` and `cli_approvable=False`.
   - The workspace resolver (§3.3); the slot and deny generation; `export_authority()`.
   - Register in `approval_ops._PROVIDERS`; add the `approvals.KINDS` and `_SUBJECT_BLOCKS` row.
   - Desktop routes: `GET …/peers/{d}/move-trust` (state, candidate workspaces) and
     `POST`/`DELETE` (file or revoke); deduplicated pending card.
2. **PR 2, headless import (core, security sign-off).**
   - `net_workset_trust` handler (`relay.py` op table, `types.OP_CAPABILITY`).
   - Anchor verification via `operator/verify.py`; D's slot; the signed ack.
   - `workset_move.import_authority` standing variant.
   - The prepare's affirmative proof (`mobility.py:2242`, `:6205`).
3. **PR 3, strict standing gate plus transaction.**
   - In `_source_prepare`/`_workset_gate_full`: owner-local intent, frozen record
     (`move_queue.enqueue`), re-checks.
   - `serve_plan` strict plus `inspected`; `serve_fetch` fence.
   - W6 in `destination_transfer`.
   - Post-commit registration-only; engage suppressed on `pending_restore` (`mobility.py:2862-2930`).
   - The `move_blocked` notice; refusal codes.
4. **PR 4, agent tool.** `sessions op=move to=`, the BLOCKED receipt, model-facing text.
5. **PR 5, local-operator-ui** (design, UX and i18n review).
   - Device-settings switch with workspace labels and ack state; onboarding last step.
   - Approvals card for `workset_move_trust`.
   - BLOCKED setup link; "Files arriving" plus Retry.

**Off by default:** no trust exists until an operator signs. Strict mode cannot be disabled. Pull,
recall and reverse moves are excluded.

**Separate bounded legacy-hardening item** (not this RFC): attended consent today is a public digest
that any same-user, `move`-capable path can present. Binding it to an operator surface is a separate
hardening ticket.

## 7. Test matrix

**Unit** (synthetic presence signer seam, `test_file_device_approval.py:118-143`):
- signature and anchor verification;
- file-only refused;
- deny dominance;
- workspace binding: same name or URL elsewhere, a repository swapped at the same path, an orphan
  branch;
- frame-claimed intent refused;
- every BLOCKED reason;
- deduplicated card.

**Two real isolated relays** (A = source, B = headless destination; the §14.1 rig; isolated
HOME/config; exact-PGID reap; **no operator reply and no terminal**):
- **Synthetic operator-policy setup:** a rig-level shim, **not product code**. It gives A a synthetic
  presence signer and B a synthetic anchor for the same key. It signs one `workset_move_trust` card via
  the real routes, and B returns its real ack.
- **Negative control:** without the shim, the move returns BLOCKED `trust_not_set_up`.
- **Happy path:**
  - a synthetic session, cwd in `~/proj/.worktrees/feat`, with 1 unpushed commit, staged, unstaged
    (including a deletion) and untracked changes;
  - the agent tool queues mid-turn, and the agent edits again before the turn ends;
  - assert on B: index ≠ worktree ≠ HEAD restored exactly, including the final edits;
  - same session id, tombstone on A, one owner, cwd retargeted, engaged with one note;
  - serve audit sequence before the first chunk;
  - A's worktree untouched plus `lop-moved.json`.
- **Every §4 failure cell**, each asserting the expected state ((a) or (b)), the worktree-byte count
  and one notice, including:
  - revoked while queued;
  - revoked mid-fetch: no chunk after the revoke;
  - B's key rotated, and a third relay C;
  - a new worktree after queueing;
  - B on an old build, and B's ack missing or stale;
  - `.env.local`, a history secret, a 1 KiB cap;
  - an unapproved repository;
  - **failure after stage, before commit** (fault injected at W6): S unchanged;
  - **failure at restore** (target made occupied after `ready`): (b), no engage, Retry → restored or
    alternate path.

**Installed Mac → node2 fixture (preview build).** It runs only after the **one initial real trust
authorization** is permitted (and node2 is anchored, or it is marked Claim B):
- disposable synthetic session;
- agent tool only;
- expect `resumed` on node2 with the source worktree kept;
- no new question to Damian.

Real app onboarding (switch, card, ack on a fresh node) is a **separate** proof.

## 8. Open questions for the manager (each with a recommendation)

1. **Is node2 anchored?** Recommend a read-only check before any fixture. If not, run Claim B for one
   test cell and schedule app re-onboarding.
2. **Should W6 (pre-commit stage restore) also apply to attended moves?** Recommend yes, but as a
   follow-up PR after PR 3. It changes the attended path's behaviour.
3. **The workspace candidate source.** Recommend this device's session primaries under
   `working_set_roots`. Revisit if users want to add folders that were never used.
4. **One signature for both halves (approval decision verified on D) or two domains?** Recommend one,
   for a single Touch ID. The security reviewer decides in PR 2.
