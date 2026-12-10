### Re-enrolment after a move retires a home's chain (design note, no code)

**Status:**
- v1 was reviewed by the independent security verdict `reenrol-sec/verdict.md` ("sound with required amendments"); the coordinating manager ruled GO on 2026-12-10. The amended note then passed the security delta `reenrol-sec/delta-verdict.md` ("amendments sound", with required clarifications), and the manager ruled option (A).
- This is the **final edit**. It folds in the delta's clarifications: the T7 guard, the floor-0 exemption, the full R1b record and T8, held ids including verified path ids and the last 64 kept at compaction, the epoch-tie residual, A4's one grant per (session, custody epoch), and grant epoch = baseline epoch.
- **Condition before any R1 code:** the randomised invariant check in §11. **It is RED on the final model** (two counterexamples, §11). Per the manager's rule, no fix is folded in here; the design goes back for a fresh architect pass.
- Source references are pinned to `origin/main` `e1656145c` under `local_operator/` unless noted.
- The note asks for less than RFC §3.4 nowhere by intent, but §11's first counterexample shows the enrol check **order** drops a HEAD-signed conflict, which the bar forbids. The listed residuals (§10) are the RFC's own: risk 4 and the §5 rollback witness.

#### The bar (as ruled, verbatim)

> "a proof from another lineage, from a retired incarnation, or at or below the anchor or the home's floor never installs and never writes; a HEAD-signed conflict at a sequence whose id the home holds is a DENIAL (RFC §3.4), never dropped as stale"

When both clauses apply, the second wins. The conflict check runs before the stale check, at every entry point (but see §11: enrol checks 1 to 3 run before enrol check 4, the conflict check):

- `observe`;
- the path and anchor checks in `enroll`;
- the path-request answers (T7).

#### Problem as found

- **The chain is keyed only by scope and baseline.** `chain_id = commitment(scope, baseline_id)` (`network/team_follow_adoption.py:259–260`). One file per chain is shared by every session on the home (`enroll` reuses it: `:444–455`).
- **A move tombstones the chain.** `retire` sets `denied="retired"` (`:612–623`). It runs from `mobility._retire_moved_follow_chain` (`network/mobility.py:6769–6788`) after the commit, once no other session names the chain. The scan at `:6781–6786` runs outside `definition_lock`. It also counts an unreadable binding as "no reference": `followed_chain_id` → `followed_receipt` → `_local_binding` returns `_UNREADABLE_STAMP`, which is not a dict, so the result is `None` (`move_team.py:168–203,3131–3137,3185–3189`).
- **The tombstone then blocks the team on that home for good.** A new baseline is refused at `:438–442`, because `_scope_chains` counts denied chains (`:494–501`). The same baseline is refused at `:454–455`. This is MAJOR-B (code+QA round 2, rig `m2b`).

**Root cause, which was there before re-enrolment.** `Publication` does not sign its lineage (`network/team_follow_records.py:91–104`). `observe` routes a proof by **scope only** (`:531`), then judges it by sequence (`:553–567`). From sequence 2 onward, the only link to the baseline is a hash chain the home cannot check until the gap is filled. So a carrier that replays a genuine proof from another lineage gets it buffered on the live chain, and then gets that chain denied:

- **MAJOR-7** (security round 3, 7581698050) showed this beside a tombstone.
- **The no-retire control** in code+QA round 3 (7581849528) showed it with no retirement at all.

**Why the round-2 incarnation (`c0754eeacfd4`, reverted in `e934397`) failed:**

| Repro | What happened on c0754ee | Bar |
|---|---|---|
| **P1, same baseline** | The home accepted 1, retired, then re-enrolled from the **baseline**. A replayed old seq 3 was `buffered`. Genuine 1 and 2 then installed `[1,2,3]`. | Old-lineage proof accepted on gap fill |
| **MAJOR-7, different baseline** | Setup: tombstone R1 (B1) next to live L (B2). A carrier sent B1 seq 3 → `buffered`. L1 and L2 → `accepted, denied`. A later replay → `sibling`. | A **non-HEAD party, replaying genuine bytes**, wrote a durable denial |

#### Options

| Option | Result |
|---|---|
| O0. Make retire "dormant" and reuse the chain | Smallest change. It fails like P1, and a restored old receipt resolves again (`require_own_session` `:735–742`). **Rejected.** |
| O1. c0754ee incarnation | Fails P1 and MAJOR-7. **Rejected** (that is the revert). |
| O2. Sign the lineage into proofs only | Fixes MAJOR-7. Same-baseline P1 still installs (NC2b). **Not enough.** |
| **O3 + A1 to A5: lineage-bound proofs, a HEAD-signed lineage epoch, a HEAD-signed anchor proven to extend the home's floor, and a home incarnation with a random component** | Meets the bar. **Recommended.** |
| O4. A separate HEAD lineage per home | Too much fan-out, and it conflicts with §3.3. **Rejected.** |

#### 1. What proofs and grants sign (canonical bytes)

**Identities and where they are minted:**

- **Lineage** (minted by the HEAD at seed): `lineage_id = FollowBaseline.predecessor_id()`.
  - `FollowBaseline` v2 adds `lineage_nonce`: 32 random bytes, b64u.
  - It also adds **`lineage_epoch`** (A1): an int ≥ 1. The first seed of a team is 1. Every re-seed is the previous outbox baseline's epoch + 1, set inside the seed transaction under the publisher's writer lock (`team_follow_publisher.py:282–293`).
  - Both fields are inside the HEAD-signed seed bytes.
- **Anchor** (signed by the HEAD per grant): the HEAD's outbox tip `(k, publication_id_k)` at issue time.
- **Incarnation** (minted by the home, A5):
  - `incarnation_id = sha256(b"lop.mesh.team-follow.incarnation.v1\0" ‖ grant.signing_bytes() ‖ home_nonce)`, where `home_nonce` is 32 bytes from `os.urandom`.
  - It is stored in the lineage file and in the receipt.

**Encoding.** All bytes use the existing `canonical()` (`team_follow_records.py:19–22`), and `_strict` (`:150–166`) refuses any other spelling. Each record gets a new v2 domain separator, so a v1 signature can never be read as v2.

**Records:**

- **`Publication` v2:** `b"lop.mesh.team-follow.publication.v2\0" + canonical({version:2, scope, lineage_id, operation:"ordinary-edit", sequence, predecessor_id, before_commitment, after_commitment})`.
  - `publication_id = sha256(those bytes)`.
  - At sequence 1, `predecessor_id` must equal `lineage_id`.
  - A **header** is `{publication, signature}` without `after`. It verifies on its own, because `after` lies outside the signed body today (`:107–110`).
- **`FollowBaseline` v2:** `{version:2, scope, seed_receipt, lineage_nonce, lineage_epoch, image}`.
- **`FollowGrant` v2:** the v1 fields (`:68–83`) plus:
  - `purpose: "create"|"reattach"`;
  - `lineage_id` (replaces `baseline_id`);
  - `lineage_epoch`, which `check_offer` requires to **equal** `baseline.lineage_epoch`, so a HEAD-side bug cannot jump the high-water mark;
  - `anchor_sequence` and `anchor_publication_id`.

  For `purpose:"reattach"` it also carries the A4 fields (§5). **Every create grant is anchored** (ruling 3).
- **`LineageSupersession` v2 (R1b):** `b"lop.mesh.team-follow.lineage-supersession.v2\0" + canonical({version:2, scope, lineage_id, lineage_epoch, by_epoch, by_lineage_id})`.
  - `scope` is the full `FollowScope` of the superseded lineage. The HEAD signs one when it re-seeds.
  - `by_lineage_id` names the new lineage, so the home can detect a later epoch tie.
- **`FollowOffer` v2:** `{grant, baseline, seed_signature, anchor: SignedPublication|null, path: [header]}`.
  - `path` holds the HEAD-signed headers for `(max(0, k−64), k]` (A2).
  - The HEAD does not know the home's floor, so it always sends the last ≤ 64.

The anchor and the incarnation are not in the proof. The HEAD publishes one chain per team (`stage_owner_save` `:293,364–370`). Old proofs are cut off by the anchor, the floor and the held-id conflict rule.

#### 2. Retired versus live: durable home state

**Lineage file.** `team-follow/<chain_key>.json`, where `chain_key = commitment(scope, lineage_id)`. This is today's `chain_id` formula, so `interest`/`outbound` keys are unchanged. `ChainState` v2 holds:

- `scope`, `baseline`, `seed_signature`;
- `denied` (lineage-terminal);
- `floor = {sequence, publication_id}`: the highest step this home ever verified on this lineage, which only ever rises;
- **at most one** `live` incarnation: `{id, home_nonce, anchor, anchor_image, accepted[], buffered[]}`;
- optionally, one outstanding `path_request`. It exists only inside an existing lineage file, because no path is ever required at floor 0 (below).

**Epoch high-water mark (A1).**

- File: `team-follow/epochs/<commitment(network_id, team_id, head_device_id)>.json` = `{lineage_epoch, lineage_id}`.
- It is raised in T1 and in T8 under the lock, and **never lowered, compacted or deleted**.
- It is **authoritative for liveness**: an incarnation counts as live only if its lineage file says `live` **and** its lineage epoch is ≥ the high-water epoch. `accepted_image`, enrol check 3 and the T4/T6 scans all use that predicate. So T8's single high-water write *is* the retirement; compacting the lineage file afterwards (T6) is housekeeping.
- It is keyed without the key epoch, so a HEAD rekey does not reset it.

**A home that never followed** the team has:

- floor `(0, lineage_id)` for every lineage (the file is absent);
- epoch high-water 0 (the file is absent), so any `lineage_epoch ≥ 1` passes;
- **no path requirement:** a grant opens at its anchor with no path. The home holds no id beyond `lineage_id`, so a HEAD-signed anchor can contradict nothing (fixes the first-create failure on a team with more than 64 saves).

**Held ids** are the ids the bar's denial clause protects, stored as `held = {sequence: id}` in the lineage file:

- `floor`;
- the live `anchor`;
- the live `accepted[]` ids;
- **verified path ids**: every header the home linked, at T1 (from the floor, or back from the anchor at floor 0) or at T7;
- after a retire, **the last 64 ids** at or below the floor, `(floor − 64, floor]`, kept at compaction (about 2 KiB).

A HEAD-signed record contradicts a held id when either holds:

- its `(sequence, id)` names a held sequence with a different id; or
- its `predecessor_id` differs from the held id at `sequence − 1`.

**Retirement** clears `live`, raises `floor`, and trims `held` to the last 64 ids, in one atomic write (`_durable_bytes` `:271–286`). That is the compaction: no proof bodies and no receipts are kept. What is never deleted:

- the lineage file's `denied` and `floor`;
- the epoch high-water file;
- `team-follow/bindings/<sha>` (`:407`).

**Restores.** Single-use is enforced **on the home only**, and only while those markers survive. A whole-home backup restore rolls back the markers, `floor` and the high-water mark. A5 keeps a replayed grant from recreating an old incarnation id. Lost floors and high-water marks fall under the RFC §5 rollback-witness residual. RFC §3.1's "single-use challenge" is met only by the create key the requester chooses; that gap is pre-existing.

**Rules.**

- **Observe** routes by the proof's signed `(scope, lineage_id)`. In order:
  1. No file → `ignored`.
  2. Lineage denied → `denied`.
  3. **Contradicts a held id → T5 denial.**
  4. No live incarnation, or `sequence ≤ anchor` → `stale`.
  5. Otherwise, today's n+1 / buffer / sibling logic (`:550–580`), within the lineage.

  Steps 1, 2 and 4 write nothing. The "conflicting baselines" branch (`:534–538`) is deleted.
- **Enrol** (`check_offer` + `enroll`, replacing `:360–395,438–455`). Checks 1 to 7 are pure verification and spend nothing:
  1. Any lineage of (network, team, HEAD) is `denied` → refuse. This is ruling 2; RFC §2 says "rekey alone cannot erase a denial".
  2. **A1:** `grant.lineage_epoch < high-water` → refuse "superseded lineage". An equal epoch with a different `lineage_id` → **T5 denial**: the HEAD signed two lineages at one epoch.
  3. Another lineage has a live incarnation → refuse.
  4. **A2:** any header in `path`, or the anchor itself, contradicts a held id → **T5 denial**.
  5. With no live incarnation: `k < floor` → refuse. **`floor.sequence == 0` → no path is required.** Otherwise `k > floor` → `path` must cover `(floor, k]`, verify against the pinned key, chain by predecessor from **`floor.publication_id`**, and end at `anchor_publication_id`. If it does not reach the floor (`floor < k − 64`), **refuse retryably, record `path_request = floor.sequence`, and never adopt** (T7 below). Over the bound, nothing opens or binds.
  6. Envelope checks: `envelope(anchor.after) == grant.envelope == envelope(baseline)`, and `_allow_edit(baseline.image, anchor.after)` (the relation is transitive: `publisher.py:162–177`).
  7. Join an existing live incarnation: `k < incarnation anchor` → refuse (x2, deferred). `k > tip` → feed the anchor through `observe`; the receipt stays pending until catch-up (`:764–765`).
  8. Then spend, write, bind (T1 or T2).
- **Receipt** v2 adds `incarnation_id`. `accepted_image` and `advanced_receipt` (`:745–797`) require the incarnation to be the live one.

**Path bound = 64.** This is the existing `MAX_BUFFERED` (`:85–88`): how far a live home already tolerates being behind the HEAD. It is reused, not newly measured. A header is about 0.7 KiB, so a path is about 45 KiB, inside `MAX_PROOF_BYTES` (`:82`). Exceeding it costs liveness only. Under R1 the create fails with a typed retryable refusal; the HEAD's next create carries a fresh grant, which succeeds once T7 has raised the floor. The bound never applies at floor 0. Under R2 the reattach re-asks automatically.

**Why the bar holds.**

- Every HEAD-signed record that could open or extend an incarnation must link to the floor's id through HEAD-signed headers. So a forked branch cannot be adopted without crossing a held id, where it is detected and denied (§3.4: "no silent branch selection or rewind").
- A fork that stops below the floor (for example, only 4′ with floor 5) contradicts no held id. Any grant on it anchors below the floor and is refused, so it is `stale` and never written.
- Carriers can cause a denial only by relaying HEAD-signed contradictions inside one lineage (the nonce plus the epoch). That is real equivocation, which §3.4 requires the home to deny.

#### 3. State machine

| # | From → to | Trigger | Evidence | Persisted, in order (all under one `definition_lock` hold, A3) |
|---|---|---|---|---|
| T1 | absent/retired → live(I, k) | checked create bind (`move_team.py:3343–3351`) or R2 reattach | designation and pin (`:208–251`); seed, grant, anchor and path signatures; enrol checks 1 to 6 | epoch high-water → spend marker → lineage file (`live`, `floor = k`) → binding write and readback (`:3390–3411`) → unlock |
| T2 | live(I) → live(I) + receipt | a second session on the lineage | enrol checks 1 to 4 and 7 | spend → (buffer the anchor if ahead) → binding → unlock |
| T3 | live → live | proof (`observe`) | as today, within the lineage | write and read back before the reply (`:309–315`) |
| T4 | live → retired | move commit (`mobility.py:7060–7061`) | under the lock, re-scan `sessions/` with `_local_binding`. **Abort on any `_UNREADABLE_STAMP` or malformed receipt.** A marker is not a reference. | one write: clear `live`, raise `floor` |
| T5 | any → denied (terminal) | HEAD-signed sibling, wrong predecessor, held-id contradiction (proof, header or anchor), epoch tie, frozen class, invalid image, `HeadRevoked` | as today, plus A1/A2 | one write |
| T6 | live(orphan) → retired | boot or reconcile finds no reference | the same scan as T4 (aborts the same way) | one write |
| T7 | floor f → f′ > f | the HEAD answers a `path_request` (interest reply `paths: {chain_key: f}`; `outbound` returns headers `(f, f+64]`) | signatures under the pinned key; same lineage; **first** the held-id check (a contradiction → T5); **then the guard**: raise the floor **only** when the lineage has no live incarnation, a `path_request` is outstanding, and the headers start at `floor+1` and link from `floor.publication_id`. Anything else writes nothing | one write: raise `floor`, add the linked ids to `held`, clear the request |
| T8 | live → retired (by epoch) | a `LineageSupersession` record (R1b) | verify under `pinned_key(root, record.scope)` (the record's **own** scope, never "some pinned key"); `record.scope` equals the lineage file's scope; `lineage_epoch` equals the stored baseline's epoch; `by_epoch > lineage_epoch`. If the high-water epoch equals `by_epoch` with a different `by_lineage_id` → T5 | **one write**: raise the high-water mark to `(by_epoch, by_lineage_id)`. Because the high-water mark is authoritative for liveness, that write retires the incarnation; receipts refuse, and later grants on the superseded lineage refuse as "superseded" (no retire loop) |

**Crash points.** T1's sequence happens inside one lock hold, but it is not one transaction:

- **After the high-water raise, before the spend:** harmless. It only refuses epochs that a verified HEAD-signed grant already proved superseded.
- **After the spend, before the lineage write:** the grant is burnt and the create fails closed, as today.
- **After the lineage write, before the binding write:** an orphan, which T6 retires.
- **Retire, T7 and T8:** each is a single atomic replace (T8 writes only the high-water file).

**Concurrent moves.** T4/T6 take the same lock that T1/T2 hold through the binding write. So a retire either precedes the enrol (the arrival opens `I′`) or sees the new receipt (`kept`). Two sessions of one team share `I`; one moving out never retires it while the other's receipt remains.

#### 4. Attack table

| Attack | Outcome | Enforced at |
|---|---|---|
| P1: replay an old seq after same-baseline re-enrolment | `stale`, never written | `observe` `sequence ≤ anchor`; path from the floor |
| MAJOR-7 and the round-3 control | `stale` / `ignored`; live lineage untouched | `observe` routes by the signed `lineage_id` (replaces `:531`, deletes `:534–538`) |
| **i-a:** pre-re-seed L1 grant on a home whose L2 is retired | refused, "superseded lineage". Nothing is spent or written, and a fresh L2 grant then opens | A1 high-water in `enroll` |
| **i-b:** stale L1 grant on a home that never followed | opens, then T8 retires it on the first exchange that carries the HEAD's supersession record. Residual 4 until then; managed work stays denied by `HANDOFF_ORDERING` | R1b |
| **i-d:** home restore (markers lost) + grant replay | a new incarnation id; old receipts and bindings refuse | A5 `home_nonce` |
| **ii:** HEAD restored to 3, re-signs 4′, 5′ (grant at 5′) | **denied**: the anchor contradicts held floor 5 | A2, T5 |
| **ii:** …then 6′ (grant at 6′) | **denied**: header 5′ (or 6′'s predecessor) contradicts held id 5 | A2 path check |
| **ii:** late sibling: original 5 relayed afterwards | `denied` (lineage already denied); on a live incarnation, a sibling above the anchor → T5 | T5 |
| **ii:** HEAD-signed conflict exactly at the anchor | **denied** (was `stale` in v1) | held-id check before `sequence ≤ anchor` |
| Path longer than 64 | refuse and request (T7); never adopt | `check_offer` |
| Carrier relays headers to a **live** lineage, or unsolicited (ii-b) | held-id contradiction → denied; otherwise nothing is written (T7 guard) | T7 |
| Supersession record signed by another team's pinned HEAD, or replayed | wrong scope or key → nothing; a replay after T8 is a no-op, and stale grants stay refused (high-water raised) | T8 |
| HEAD signs two lineages | at most one live per (network, team, HEAD); an equal epoch → T5 | `enroll` |
| **v:** retire racing an in-flight bind | waits for the lock, then `kept`; an unreadable binding aborts the scan | A3 |
| Rogue or undesignated HEAD; same-name member key | refused; its proofs → `ignored` | `_designated` (`HEAD_DESIGNATION` is `None`, `:205`); `pinned_key`; `check_offer` |
| Home chain file rolled back or deleted | an older live state → pending, then catch-up; an absent incarnation → refused; a lost floor or high-water mark → §5 residual (a same-lineage old grant opens and catches up, i-c, benign) | `accepted_image` |
| Forked session | the receipt is stripped and a marker inherited (`move_team.py:270–271`); it never asks | A4 (a marker with no `via` = fork) |
| Clock skew | no wall-clock input anywhere | none |
| v1 frame or record | refused, nothing written (verdict iv) | `handle_frame` `:681–682`; `_strict` |

#### 5. Automatic re-attach (no operator click)

**(a) A fresh session on a home with a tombstone needs R1 only.** The create grant anchors at the HEAD tip with a path, so the session binds the **current** revision. Nothing else changes in:

- `relay._op_session_create` (`relay.py:12385–12407`);
- `resume.bind_session_attachment` (`resume.py:1364–1378`).

**(b) The same session moved back (A→B→A) needs R2, gated by §6.**

1. The arrival carries the move marker (`source_offer` `move_team.py:2826–2830`).
2. It restores as **pending**, not refused (`restore_bound` `:2942–2944`). The session shows the existing quiet line once (`session.attachment.json:12`), and admission raises the typed retryable `AttachmentUnavailable` (`session.py:11823–11829`). Nothing runs or queues, and there is no reclick.
3. On the next exchange started by the pinned HEAD (`definitions.py:2312`, `team_follow_adoption.py:697–715`), the interest reply carries the reattach request.
4. The HEAD checks its own start and move records and current custody, then returns a reattach offer.
5. The home runs T1 or T2 and CAS-replaces marker → receipt under the lock. It reconciles through `restore_bound` + `attach_team(_verified_bound=True)` (`session.py:11717–11786`) and shows "updated and reattached automatically" (`:14`) once.

#### 6. A4: reattach request and grant (gates R2 only; R1 is unaffected)

1. **The home is the link peer.** The HEAD issues a reattach grant only when all of these hold:
   - `grant.home_device_id` equals the authenticated peer of the link the request arrived on;
   - that peer is the HEAD's custody record for the session;
   - the offer (team content) is sent **only on that link**.

   On the home, `reattach` entries are included only in interest replies to the pinned-HEAD link. That link is an audience filter, never authority (ruling 6).
2. **One uniform refusal.** No record, other custody, detached, stale epoch and cap exceeded all return the same `not_granted`, so no session existence or placement leaks. The home stays pending and re-asks at most once per HEAD-started exchange. A refusal never becomes a terminal state, because the home cannot know why.
3. **Numeric cap and idempotency.**
   - At most `MAX_PROOFS_PER_FRAME` = 8 requests per interest reply (`:84`). Each answer is one offer of up to `MAX_PROOF_BYTES`, so a reply stays inside the existing 4 MiB proofs-frame budget.
   - The HEAD keeps **at most one outstanding grant per `(session_id, custody_epoch)`** and returns the same bytes on a repeat. A lost reply therefore never mints a second grant, and the HEAD store stays bounded by its own sessions.
   - The home's 32-byte `request_nonce` (persisted with the marker) only correlates replies; a new nonce **replaces** the outstanding grant rather than adding one.
4. **Bound to the move.** The marker gains `{via:"move", move_id, custody_epoch}`. The grant signs `marker_move_id` and `custody_epoch`, and the home requires equality with its marker and with the current custody epoch (RFC §5 lifecycle lane, not shipped).
5. **Older markers.** A marker without `via` (an older build, or `move_team.py:270–271`) counts as a **fork** and never asks.
6. **Topology.** Over a hop-by-hop relay there is no pinned-HEAD link, so the session stays pending (residual 4).

#### 7. Migration and compatibility

- **Switch off everywhere.** `teams._TEAM_FOLLOW_PUBLICATION_ENABLED = False` (`teams.py:101`), and the relay ignores `team_follow` (`relay.py:12386`). v1 state exists only in disposable QA homes.
- **v1 state is refused and never auto-deleted** (ruling 7):
  - `_strict` refuses it;
  - `managed_binding` denies a malformed receipt (`move_team.py:3140–3164`);
  - QA rigs reset HOME.
- **Wire:**
  - `PROOF_VERSION` becomes 2, and a v1 frame is refused (`:681–682`);
  - nit from the verdict: `push` must check the reply's `version` before reading `chains`, `paths` or `reattach` (`:700–709`).
- **Older binary over v2 state:** a 1B binary fails `_strict` and denies (RFC §3.5); pin it with a test.
- **Unchanged:** #4605 and #4939; no new i18n strings.

#### 8. Two further questions

**(a) Should a grant carry a validity bound?**

Background:
- Grants never expire.
- A create that fails before or at the `mkdir` frees its key (`relay.py:12348–12353`), so its requester can present the same unspent grant later, indefinitely.
- A wall-clock expiry is excluded because of skew.

Two bounds were considered:
- **A sequence bound** ("valid while the HEAD tip ≤ anchor + N"). The home cannot evaluate it. The only HEAD sequence it knows is its own floor, and A2 already uses that: below the floor is refused, a contradiction is denied.
- **An epoch bound.** This is exactly A1. The grant already carries `lineage_epoch` (signed in both the grant and the baseline). A superseded grant is therefore refused on every home that holds state for that team at a newer epoch, which covers every home where it could displace or shadow a newer lineage (i-a).

What remains is a home that never saw a newer epoch (i-b). No field inside the grant can fix that, because the home lacks the freshness fact. Only a later HEAD statement can supply it.

**Recommendation:** add no validity field. Close i-b with the RFC's own §3.4 mechanism: a **HEAD-signed `LineageSupersession` record** (§1, T8). The HEAD keeps one per re-seed, and `outbound` serves it to any home whose interest names that lineage. T8 raises the home's high-water mark, which both retires the dead lineage and refuses any further stale grant for it. This is slice **R1b**, which gates enablement.

Same-lineage old grants need nothing more. They are refused below the floor, or, on a home without a floor, they open and catch up (i-c, benign).

**(b) A3 lock choice: hold `definition_lock` from enrol through the binding write.**

The span runs from `follow.enroll` (`move_team.py:3351`) to `_write_local_binding` (`:3390–3411`). In between there is only local work:
- `explicit_local` (`:3352–3354`);
- role suggestions: `_read_local_role_suggestions` and `_attached_role_suggestions` → `harness.subagent._profile_suggestion`, an agent-registry read (`:3355–3362,3695–3736`);
- the continuation recheck: `_local_binding`, `_attachment`, `_local_instruction_continuation` (`:3363–3375`);
- the write itself, a temp file plus `replace`, which takes no lock (`:206–245`).

The caller chain is `relay._op_session_create` → `resume.bind_session_attachment` → `authorize_named_team` → `bind_runtime_authority` (`relay.py:12385–12407`, `resume.py:1364–1378`). It runs after the frame is in hand, so **no network I/O happens inside the span**. The lock is a reentrant RLock plus flock (`definition_transaction.py:81–100`), so `enroll`'s inner `with definition_lock` (`:434`) nests. The documented order, definition lock before registry locks (`:84–86`), is kept.

**Recommendation:** hold the lock, and add a binding readback before unlocking. Reject pending-bind counting: it adds durable state with its own crash and GC semantics. For R2, the reattach enrol and CAS run after the offer frame arrives and before the reply; the request to the HEAD is never under the lock.

The scans in T4 and T6 use `_local_binding`, and **abort, never retire**, on any `_UNREADABLE_STAMP` or malformed receipt. T6 retries at the next boot or reconcile. The added hold time is unmeasured; R1's tests record it against the 2 s acquire timeout (`:81`).

**x2 (out-of-order legitimate grants):** a grant anchored below the live incarnation's anchor is refused. This is deferred as a known liveness refusal.

#### 9. Slice plan

**R1: `feat(mesh): lineage-bound team-follow proofs and anchored re-enrolment` (≤3 h, switch still off).** First edits:

- `team_follow_records.py`: v2 records; `lineage_nonce`; `lineage_epoch`; `lineage_id`; anchor; `purpose`; a header type.
- `team_follow_publisher.py`: `stage_owner_save` signs `lineage_id`; `_tip` checks it (`:180–200,364–370`); the seed sets the epoch.
- `team_follow_adoption.py`:
  - v2 `FollowOffer`, `FollowReceipt` and `ChainState`;
  - the epoch high-water file;
  - `check_offer`: path, held-id check and envelope;
  - `enroll`: new, join or refuse, with the A5 nonce;
  - `observe`: lineage routing, held-id check, then `stale`;
  - `retire_unreferenced`: scan under the lock, abort on unreadable;
  - `interest` and `outbound`: `paths` (T7);
  - `accepted_image` and `advanced_receipt`;
  - `PROOF_VERSION`.
- `move_team.bind_runtime_authority` (`:3343–3411`): the lock spans enrol → binding write and readback.
- `mobility._retire_moved_follow_chain` (`:6769–6788`) calls the locked variant.

**Red-first tests** (`tests/network/test_team_follow_adoption.py`):

1. m2b, same baseline and new baseline: re-enrolment succeeds.
2. P1 → `stale`, the bytes are unchanged, and nothing installs after the gap fills.
3. MAJOR-7 through `handle_frame` from the carrier, and the round-3 control.
4. Old receipts and the original grant refuse.
5. i-a refused as superseded; an epoch tie is denied.
6. ii: a 5′ anchor → denied; a 6′ path → denied; the late original 5 → denied.
7. A conflict at the anchor → denied; a 4′ alone → `stale` with no write.
8. Path > 64 → refused, request recorded, no spend or open; after T7, a fresh grant opens. At floor 0 (never followed, HEAD tip 100) the first create opens with no path.
8b. T7 guard: headers relayed to a **live** lineage, or with no request outstanding, or not starting at `floor+1` → nothing written; a contradicting header → denied.
8c. `grant.lineage_epoch ≠ baseline.lineage_epoch` → refused.
9. A retire interleaved **between enrol and the binding write** waits, then `kept`.
10. An unreadable binding aborts T4/T6.
11. i-d: restore + replay gives a new incarnation id.
12. Join: a conflicting anchor → denied; an anchor ahead → pending, then adopted.
13. v1 shapes and frames → refused, nothing written; a 1B binary refuses v2.
14. An equivocation denial blocks every lineage.
15. Switch-off parity and the no-import tests stay green.

Each guard gets a single-guard revert that turns red.

**R1b: HEAD-signed lineage supersession** (records, `outbound`, T8; ≤1 h, or folded into R1 if it stays small). Tests: i-b retires on the first exchange, and a second stale L1 grant is then refused as superseded (no loop); a record signed by another team's pinned HEAD, or naming another scope, writes nothing; an unsigned record writes nothing; `lineage_epoch` ≠ the stored baseline's → nothing; `by_epoch ≤ lineage_epoch` → nothing; a tie with a different `by_lineage_id` → T5.

**R2: moved-back reattach.** It is gated on §6 (A4) and on the RFC §5 custody epoch, and goes with RFC Slice 2. First edits:
- marker provenance at `move_team._rebind_marker` and `:270–271`;
- `restore_bound :2942–2944` returns pending;
- `reattach` in `interest`, `handle_frame` and `push`;
- `adoption.reattach`;
- the HEAD-side issuer with its one-outstanding-grant store.

Tests: zero-gesture A→B→A on two disposable relays; a fork or a `via`-less marker never asks; a non-custodian link gets `not_granted` and no content; the cap; same-nonce idempotency; 0 provider requests while pending.

**Stays off in all of them:** the switch, `HEAD_DESIGNATION`, `HANDOFF_ORDERING` (`:817–823`) and the production grant issuer. **R1 alone never switches anything on** (ruling 4). Enablement needs R1, R1b and R2.

#### 10. Rulings (coordinating manager, 2026-12-10)

1. **The bar** is restated as quoted at the top.
2. **Yes:** a non-retire denial (equivocation, epoch tie, revoked HEAD) keeps blocking the team on that home on every lineage. Recovering from it needs its own operator-approved design.
3. **Yes:** **every** create grant is anchored.
4. **Yes:** R1 alone never switches anything on.
5. **The nonce:** `lineage_nonce` is added. The epoch (A1) is added alongside it.
6. **Yes:** link identity is used only as an audience filter for reattach (made concrete in A4).
7. **Yes:** v1 disposable state is refused and never auto-deleted.

**Where the bar is met, and the residuals.** Every row in §4 holds by construction **except** the enrol ordering counterexample in §11 (a HEAD-signed conflict carried by a grant that checks 1 to 3 refuse is dropped, not denied), and R2 has the §11 liveness counterexample. Residuals, none of which asks for less than RFC §3.4:

- i-b until R1b lands, which is why R1b gates enablement;
- a whole-home restore that rolls back the floor, high-water mark and spend markers (the RFC §5 rollback-witness limit);
- **an epoch tie after a HEAD restore:** a HEAD restored to before a re-seed that then seeds again signs a second lineage at the same epoch. Each home that saw the first is driven to a T5 denial, which under ruling 2 blocks the team on that home **permanently** (§5 rollback witness plus ruling 2);
- a reattach that stays pending with no direct HEAD link (residual 4);
- x2.

**Spike and checker.** The earlier `spike_amended.py` (57/57) is superseded by the randomised check in §11.

**Watch during rollout:**
- `stale`/`ignored` counts;
- denials by reason (any carrier-attributable denial is a stop);
- path requests and T7 rounds;
- superseded refusals and T8;
- reattach pending time and `not_granted` counts;
- incarnations per lineage;
- T6 aborts.

Stop on any managed send without a live incarnation, or any old receipt that resolves.

#### 11. Randomised invariant check (condition before any R1 code)

**Files** (architect scratch (node-local scratch, not published)): `invariants.py` (checker and model), `run_all.sh` (the recorded runs), `invariants.out` (their output). It models routing and state only, with no crypto, disk or transport. A signer field stands for a valid signature.

**Actors and moves.**
- **HEAD:** saves, bursts of 70 saves, re-seeds (which emit a supersession record), backups and restores (forks and epoch ties), create grants, reattach grants under A4, and honest pushes. Each push carries proofs after the cursor, path answers, supersession records, reattach and create grants, in shuffled order.
- **Carrier:** relays, replays and reorders any record ever signed. It truncates or splices grant paths, injects unsolicited header runs, and forges unsigned, rogue-member or other-team records.
- **Two homes:** moves out and back (custody epoch and `move_id`), boot scans, transiently unreadable bindings, forks, and whole-home backups and restores.
- **A3 off only:** enrol and the binding write become separate steps.

**Invariants**, checked after every delivery against ghost state the model never reads:
- **I1:** a proof from another lineage, or at or below the anchor or floor, never writes, and nothing installs at or below the floor.
- **I2:** a HEAD-signed conflict with an id the home verified (with 64-id retention at retire) leaves that lineage denied.
- **I3:**
  - (a) no retired incarnation is live in its own timeline;
  - (b) an opened incarnation id never existed in any timeline;
  - (c) a binding is written only naming a live incarnation.
- **I4:** only a designated, addressed, unspent grant that this timeline has not seen superseded enrols, and a reattach needs a matching move marker.
- **L1 (no adversary):** after a bounded quiescence of 80 push rounds, every non-fork session is attached and caught up, and every create is satisfied.

**Results on the final model: RED.** No fix is folded in (manager's rule).

| Run (recorded seeds) | Steps | Result |
|---|---|---|
| Safety, strict I2, seeds 1–200 × 1,500 | 181,919 (stops at the first red per seed) | **119 seeds red, all I2** |
| Safety, diagnostic (grants refused at enrol checks 1–3 exempt from I2), seeds 1–200 × 1,500 | 300,000 | green: no other invariant fails |
| Liveness, seeds 1–100 × 400 + 80 rounds | 40,000 | **3 seeds red, L1** (20, 67, 79) |

**Counterexample 1 (I2, R1): the enrol check order drops a HEAD-signed conflict.** Seed 6, step 601. Minimal trace (10 actions):
1. HEAD backup at L1 tip 0.
2. Create for A, then a save (L1 seq 1 = P1), then a push: A opens L1 at anchor 1 (floor 0), so A holds P1.
3. Re-seed to L2, then a push: T8 raises A's high-water mark to epoch 2.
4. HEAD restored to the backup. It saves P1′ (L1 seq 1, a different id) and issues a create grant on L1.
5. Enrol check 2 (A1) refuses it as **superseded** before check 4 (held-id conflict) runs. The HEAD-signed P1′ contradicts held P1 and is dropped, not denied.

Variant: enrol check 1 (team already denied through another lineage) drops a contradiction about a **live** lineage X. X is not denied, and its sessions keep following a HEAD known to equivocate on X.

The carrier could still relay the same bytes as a proof, and `observe` would deny. But the bar says "never dropped".

**Counterexample 2 (L1, R2): A4's one-outstanding-grant rule meets x2.** Seed 20. Minimal trace (14 actions):
1. A follows L at anchor 4. Session S moves to B, and A retires its incarnation (floor 4).
2. A burst of 70 saves.
3. S moves back to A, and a create for A is requested.
4. Push: both the reattach grant G_r (anchor 74) and the create grant are refused "path needed", because 74 > 4 + 64.
5. Push: the T7 headers raise the floor to 68 (after the grants in that exchange).
6. One save.
7. Push: a fresh create grant opens A's incarnation at 75. The outstanding G_r (anchor 74, the same bytes forever under A4) is refused as x2, "below the incarnation anchor".

S never reattaches. This is the honest system, with no adversary.

**Controls.** Each is red, with first failing seed and step. Safety controls use the diagnostic I2 scope, so the red is not the final model's own I2 red.

| Amendment off | First red |
|---|---|
| A1 | safety seed 1, step 55, I4: a superseded L1 grant enrols |
| A2 | safety seed 1, step 285, I2: a joining grant carrying a contradiction is not denied |
| A3 | safety seed 1, step 61; liveness seed 1, step 40. I3(c): a binding is written naming a retired incarnation |
| A5 | safety seed 4, step 757, I3(b): an incarnation id is re-created after a home restore |
| T7 guard | safety seed 1, step 30, I1: a proof at or below the floor writes |
| Floor-0 exemption | liveness seed 4 (green on the final model), L1: the first create never attaches |
| R1b high-water raise | safety seed 1, step 55, I4: after T8, a second stale L1 grant re-opens L1 |
