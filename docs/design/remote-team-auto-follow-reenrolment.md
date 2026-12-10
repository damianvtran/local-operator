### Re-enrolment after a move retires a home's chain (design note, no code)

**Status:** design note for the coordinating manager, to read before any code. An architect pass and its own security review follow. Source references are pinned to `origin/main` `e1656145c` under `local_operator/` unless noted. It stays inside the threat boundary in §2. The only places it asks for more are listed under "Open questions".

#### Problem as found

- **The chain is keyed only by scope and baseline.** `chain_id = commitment(scope, baseline_id)` (`network/team_follow_adoption.py:259–260`). One file per chain is shared by every session on the home (`enroll` reuses it: `:444–455`).
- **A move tombstones the chain.** `retire` sets `denied="retired"` (`:612–623`). It runs from `mobility._retire_moved_follow_chain` (`network/mobility.py:6769–6788`) after the commit, once no other session names the chain. The scan at `:6781–6786` runs outside `definition_lock`.
- **The tombstone then blocks the team on that home for good.** A new baseline is refused at `:438–442` ("already follows another baseline"), because `_scope_chains` counts denied chains (`:494–501`). The same baseline is refused at `:454–455` ("chain is denied"). This is MAJOR-B (code+QA round 2, rig `m2b`).

**Root cause, which was there before re-enrolment.** `Publication` does not sign its lineage (`network/team_follow_records.py:91–104`). `observe` routes a proof by **scope only** (`:531`), then judges it by sequence against whatever chain it finds (`:553–567`). From sequence 2 onward, the only link to the baseline is a hash chain the home cannot check until the gap is filled. So a genuine proof from another lineage, replayed by a carrier, gets buffered on the live chain. When the gap fills, it denies that chain as "wrong predecessor" or "sibling":

- **MAJOR-7** (security round 3, 7581698050) showed this beside a tombstone.
- **The no-retire control** in code+QA round 3 (7581849528) showed it with no retirement at all.

**Why the round-2 incarnation (`c0754eeacfd4`, reverted in `e934397`) failed the four-part bar:**

| Repro | What happened on c0754ee | Bar |
|---|---|---|
| **P1, same baseline** | The home accepted 1, then retired, then re-enrolled from the **baseline**. A replayed old seq 3 was `buffered`. Genuine 1 and 2 then installed `[1,2,3]`. | (1) "a replayed old-lineage proof is never accepted when the gap fills": **not shown**. With the same root, sequence and predecessor, old and new are the same bytes. |
| **MAJOR-7, different baseline** | Setup: tombstone R1 (B1) next to live L (B2). A carrier sent B1 seq 3 → `buffered`. Genuine L1 and L2 → `accepted, denied ('wrong predecessor')`. Replaying after L passed seq 3 → immediate `sibling`. Afterwards both baselines refused re-enrolment. | (1) failed. A **non-HEAD party, replaying genuine bytes**, wrote a durable denial. `_on_lineage` (c0754ee `:574`) only screened R1's known prefix. |
| Bars (2) to (4) | Old receipts refused, archive never loaded, only a fresh designated grant re-enrols | PASS. This design must keep all three. |

#### Options

| Option | Result |
|---|---|
| O0. Make retire "dormant" (stop advertising, never deny) and reuse the chain | Smallest change. It fails (1) like P1. It also fails (2): a restored old receipt (same session id, `require_own_session` `:735–742`) resolves again. **Rejected.** |
| O1. c0754ee incarnation | Fails (1) and MAJOR-7. **Rejected** (that is the revert). |
| O2. Sign the lineage into proofs only (MAJOR-7 option b) | Fixes MAJOR-7 and the control. Same-baseline P1 still installs old proofs on gap fill (the spike's NC2b reproduces it). **Not enough on its own.** |
| **O3. Lineage-bound proofs + HEAD-signed anchor + home incarnation** | Meets (1) to (4) as stated. **Recommended.** |
| O4. A separate HEAD lineage per home | The HEAD would sign every save once per home, and its outbox would list homes. Too much fan-out, and it conflicts with §3.3 ("no session rosters … in the publication stream"). **Rejected.** |

#### 1. Proofs sign their lineage (canonical bytes)

There are three identities, minted in three places:

- **Lineage** (minted by the HEAD at seed): `lineage_id = FollowBaseline.predecessor_id()`. `FollowBaseline` v2 adds `lineage_nonce` (32 random bytes, b64u), so two seeds can never collide even with an identical image or seed receipt.
- **Anchor** (signed by the HEAD per grant): the HEAD's outbox tip `(k, publication_id_k)` at the moment it issues the grant, read under the publisher's writer lock (`network/team_follow_publisher.py:282–380`).
- **Incarnation** (minted by the home per (re-)enrolment): `incarnation_id = sha256(grant.signing_bytes())` of the grant that opens it. It is unique because grants are single-use (`_spend_grant` `:398–418`, never pruned).

All bytes use the existing `canonical()` (`team_follow_records.py:19–22`): sorted keys, `(",",":")`, UTF-8, no NaN. Strict parsing (`_strict` `:150–166`) refuses any other spelling. Each record gets a new domain separator, so a v1 signature can never be read as v2.

- `Publication` v2: `b"lop.mesh.team-follow.publication.v2\0" + canonical({version:2, scope:{…FollowScope v1…}, lineage_id, operation:"ordinary-edit", sequence, predecessor_id, before_commitment, after_commitment})`.
  - `publication_id = sha256(those bytes)`.
  - At sequence 1, `predecessor_id` must equal `lineage_id`.
- `FollowBaseline` v2: domain `…seed.v2\0`, with fields `{version:2, scope, seed_receipt, lineage_nonce, image}`.
- `FollowGrant` v2: domain `…bind-grant.v2\0`. Fields are those of v1 (`:68–83`) plus `purpose: "create"|"reattach"`, with `baseline_id` renamed `lineage_id`, and `anchor_sequence` (≥0) and `anchor_publication_id` added. When the sequence is 0, the anchor is `lineage_id`.
- `FollowOffer` v2: `{grant, baseline, seed_signature, anchor: SignedPublication|null}`. `anchor` is required when `anchor_sequence > 0`. Its `after` is the image the session binds.

A proof binds team, HEAD key, key epoch, trust incarnation, network (all via `scope`), its lineage, its exact predecessor, and the before and after images. The anchor and incarnation are *not* in the proof. The HEAD publishes one chain per team (`stage_owner_save` `:293,364–370`), so a per-home field would force fan-out (O4). Old proofs are cut off by the grant's anchor instead (section 2).

#### 2. Telling a retired lineage or incarnation from a live one

**Lineage file.** `team-follow/<chain_key>.json`, where `chain_key = commitment(scope, lineage_id)`. This is the same formula as today's `chain_id`, so `interest`/`outbound` (`:626–672`) are unchanged. `ChainState` v2 holds:

- `scope`, `baseline`, `seed_signature`;
- `denied` (lineage-terminal);
- `floor = {sequence, publication_id}`: the highest step this home ever verified on this lineage, which only ever rises;
- **at most one** `live` incarnation: `{id, anchor_sequence, anchor_publication_id, anchor_image, accepted[], buffered[]}`.

**Retirement** clears `live` and raises `floor`, in one atomic write (`_durable_bytes` `:271–286`). That is the compaction: a tombstone keeps no proof bodies and no receipts. Retired incarnation ids need not be kept for safety: a receipt resolves only if its `incarnation_id` **equals the live one**, and spent grants can never mint the same id again. The durable state that must never be deleted is:

- the lineage file's `denied` and `floor`;
- `team-follow/bindings/<sha>` (`:407`).

**Rules:**

- **Observe** routes by the proof's own signed `(scope, lineage_id)`. Outcomes:
  - no file → `ignored`;
  - lineage denied → `denied`;
  - no live incarnation, or `sequence ≤ anchor_sequence` → **`stale`**.
  - **No write in any of these three cases**: there is no buffering, no denial, and no "conflicting baselines" branch (`:534–538` is deleted).
  - Otherwise, today's n+1 / buffer / sibling logic runs *within that lineage* (`:550–580`). A durable denial is now reachable only from HEAD-signed bytes on the **same** lineage: a real HEAD equivocation.
- **Enrol** (`enroll` replaces `:438–455`):
  - Refuse if any lineage file for (network, team, HEAD device) is `denied`. This keeps today's rule; RFC §2: "rekey alone cannot erase a denial".
  - Refuse if **another** lineage has a live incarnation (two lineages never live together).
  - With no live incarnation: require `anchor ≥ floor`. If they are at the same sequence, the ids must match; otherwise refuse ("HEAD behind or forked"). Then open a new incarnation.
  - With a live one, **join** it:
    - an anchor below the incarnation's anchor is refused;
    - an anchor at or below the tip with a different id is a HEAD-signed conflict → denied;
    - an anchor above the tip is fed through `observe`; the receipt's generation is `k`, and it stays pending until the chain catches up (`accepted_image` `:764–765`).
- **Receipt** v2 adds `incarnation_id`. `generation` and `publication_id` are absolute and counted from the anchor. `accepted_image` (`:745–773`) and `advanced_receipt` (`:790–797`) require the receipt's incarnation to be the live incarnation, and `generation ≥ anchor_sequence`.

**Why old proofs cannot satisfy the new incarnation.** Every proof the HEAD signed before the grant has `sequence ≤ k`, because the outbox is append-only and the issuer reads its tip under the writer lock. The home enforces `sequence ≤ anchor → stale` and `anchor ≥ floor`. The one exception is a rollback of the HEAD's outbox (attack table). The anchor (HEAD tip) is an **issuer invariant**; the home can only check it against the floor. That is why open question 1 restates bar (1).

#### 3. State machine

| # | From → to | Trigger | Evidence checked | Persisted, in order |
|---|---|---|---|---|
| T1 | absent/retired → live(I, k) | checked create bind (`bind_runtime_authority` `move_team.py:3244,3343–3351`) or a reattach grant (R2) | designation and pin (`:208–251`); seed, grant and anchor signatures; `lineage_id` match; `envelope_commitment(anchor.after) == grant.envelope == envelope(baseline)`; `_allow_edit(baseline.image, anchor.after)` (the relation is transitive: `publisher.py:162–177`); `anchor ≥ floor` | spend marker → lineage file (one write) → binding receipt (the atomic binding write `move_team.py:3409`) |
| T2 | live(I) → live(I) + receipt | a second session on the same lineage | as T1, plus anchor vs tip as above | spend → (buffer the anchor if it is ahead) → binding |
| T3 | live → live | proof (`observe`) | as today, scoped to the lineage | write and read back before the reply (`:309–315`) |
| T4 | live → retired | move commit (`mobility.py:7060–7061`) | **under `definition_lock`**, re-scan `sessions/` for a receipt naming this `(chain, incarnation)`; a marker does not count | one write: clear `live`, raise `floor` |
| T5 | any → denied (terminal) | HEAD-signed sibling, wrong predecessor, frozen class, invalid image; `HeadRevoked` with an authenticated record in hand | as today (`:545–559`, `:593–609`) | one write |
| T6 | live(orphan) → retired | boot or reconcile finds no referencing receipt | the same scan as T4, under the lock | one write |

- **Same baseline:** T4, then T1 on the same file. This gives a new `I'` with `k' ≥ floor`. Old receipts name `I`, so they are refused.
- **New baseline:** T1 on a new file. The old file has no live incarnation, so the "other live lineage" check passes, and its proofs come back `stale`.

**Crash points.**

- **After the spend, before the file write:** the grant is burnt and the create fails closed (as today). For R2, the home asks again and the HEAD issues a new grant.
- **After the file write, before the binding write:** an orphan live incarnation with no receipt. It is harmless (nothing adopts it), and T6 retires it. That also makes MINOR-2, the "reconcile-completed commit never retired" residual, benign.
- **During retire:** a single atomic replace, so the file is either before or after.

**Concurrent moves.**

- **A→B while B→A (two sessions of one team swapping):** on each home, T4's scan under the lock and T1/T2's enrol are serialised. If enrol wins, the arrival joins `I` and nothing is retired. If retire wins, the arrival opens `I'`. Today's unlocked scan (`mobility.py:6781–6786`, security round-2 MINOR-8) could retire an incarnation that has just been joined. That outcome is fail-closed, but it breaks "automatic".
- **Two sessions of one team on one home:** they share `I`. One moving out never retires `I` while the other's receipt remains (the spike case "S1 moves out, S2 remains").

#### 4. Attack table

| Attack | Outcome under O3 | Enforced at (new or changed) |
|---|---|---|
| P1: replay an old seq on the same baseline after re-enrolment | `stale`; nothing written; never installs, including after the gap fills | `observe`: `sequence ≤ anchor`; `enroll`: `anchor ≥ floor` |
| MAJOR-7: carrier replays B1 seq 3 beside live B2 | `stale` (B1 has a tombstone) or `ignored` (no B1 file); B2 untouched | `observe` routes by the signed `lineage_id` (replaces `:531`, deletes `:534–538`) |
| Round-3 no-retire control | `ignored` | same |
| Replay a genuine old proof (any lineage, any time) | `stale`, `ignored` or `duplicate`; never a denial | same, plus `:554–556` |
| Old receipt or grant from a retired incarnation (restored backup, copied binding) | refused: the incarnation is not live, and the grant is already spent | `accepted_image` incarnation check; `_spend_grant` `:410–412`; `require_own_session` |
| HEAD signs two lineages (re-seed) | at most one live per (network, team, HEAD) on a home; a second grant is refused while the first is live; the other lineage's proofs are `ignored` | `enroll` "other live lineage" rule |
| HEAD equivocates within one lineage, or signs a conflicting anchor | durable denial, now reachable **only** from HEAD-signed bytes | T5; `enroll` join check |
| HEAD outbox rolled back on disk (backup restore), then re-signs seq n′ | old n can install (it is HEAD-signed and in the envelope); the genuine n′ then denies as a sibling. An anchor below the home's floor is refused. **Residual:** the RFC already requires a separately proved rollback witness (§5) | `enroll` floor check; T5 |
| Rogue or undesignated HEAD; same-name member key | refused at the offer; its proofs name its own scope → `ignored` | `_designated` (`HEAD_DESIGNATION` is `None` in production, `:205`); `pinned_key`; `check_offer` `:363–383` |
| Rollback of the home's chain file | to an older live state: the receipt is ahead → pending, then catch-up. To before `I` existed: refused. The file deleted: old receipts refused, and `floor` is lost (it only defended against a HEAD rollback). Same-uid writes stay outside the threat model (security round 3) | `accepted_image` (`:757,764`) |
| Forked session | the receipt is stripped and a marker inherited (`move_team.py:270–271`); it never asks for a reattach (R2 marker provenance); the HEAD has no record of it | `require_own_session`; R2 |
| Clock skew | no effect: no wall-clock input anywhere; ordering is by sequence and hash, and grants carry no expiry | none (keep it that way) |
| v1 or unknown-version frame or record | refused, nothing written | `handle_frame` version check (`:681–682`); `_strict` |

The spike (`scratchpad reenrol/spike.py`, pure in-memory, no crypto or disk) passed **27/27**: P1, MAJOR-7, the control, two lineages, join and retire with two sessions, HEAD rollback, and 6 permutations with old replays interleaved. **Negative controls:**

- Routing by scope instead of lineage reproduces MAJOR-7 exactly: `buffered`, then `accepted, denied`.
- Re-enrolling at the baseline instead of the HEAD tip reproduces P1: `buffered, accepted, accepted`.

It does not prove filesystem durability, signatures or transport.

#### 5. Automatic re-attach (no operator click)

**(a) A fresh session of the team, created on a home with a tombstone.** This needs only R1. The HEAD's create grant anchors at its tip, so the home opens `I'` and the session binds the **current** revision. Today it starts at the baseline and catches up. Nothing else changes in `relay._op_session_create` (`network/relay.py:12385–12407`) or `resume.bind_session_attachment` (`resume.py:1364–1378`).

**(b) The same session moved back (A→B→A).** It arrives with the rebind marker (`source_offer` `move_team.py:2826–2830`, `mark_arrival_detached` `:2859–2880`). This needs R2:

1. A move marker (not a fork marker) restores as **pending** rather than refused (`restore_bound` `:2942–2944`). The session shows the existing quiet line once: "Team {team} isn't active here yet — waiting for a verified update." (`i18n/catalogues/en/session.attachment.json:12`). Admission raises a typed retryable `AttachmentUnavailable` (`session/session.py:11823–11829`). No turn runs, nothing is queued, and there is no reclick action.
2. On the next follow exchange, the HEAD's `push` (`definitions.py:2312`, `team_follow_adoption.py:697–715`) asks for interest. The home's reply adds a bounded `reattach` list `{session_id, team_id}`. It includes that list **only** when the asking link is the pinned HEAD device. The link is used as an *audience* filter for confidentiality, never as authority.
3. The HEAD treats the request as a hint, not evidence (RFC §4: "never enroll from an inbound mesh claim"). It checks **its own** records: an authoritative start or move receipt for that session and team, no deliberate detach, current custody equal to this home (a lifecycle custody epoch, RFC §5), and the same frozen envelope. It then returns a `purpose:"reattach"` grant anchored at its tip, in the proofs frame.
4. The home verifies it as `check_offer` does: purpose, `session_id` equal to an existing local directory holding a move marker, home device, and custody epoch. It runs T1 or T2, then CAS-replaces marker → receipt in one binding write, then reconciles through `restore_bound` + `attach_team(_verified_bound=True)` (`session.py:11717–11786`). The status line is "Team {team} updated and reattached automatically." (`:14`), shown once and deduplicated by the existing seen-generation logic (`:11754–11760`).
5. If the HEAD answers that it holds no record, or the epoch is stale, the session shows the refused line once (`:15`). A HEAD that is offline leaves the session pending. That is residual risk 4, a disconnected device.

#### 6. Migration and compatibility

- **Switch off everywhere.** `teams._TEAM_FOLLOW_PUBLICATION_ENABLED = False` (`teams.py:101`), and the relay ignores `team_follow` while it is off (`relay.py:12386`). So no production chain, outbox, receipt or proof exists. v1 state exists only in disposable QA homes.
- **v1 state is refused, not migrated or deleted:**
  - `_strict` refuses `ChainState`/`FollowReceipt` v1;
  - `managed_binding` already treats a malformed receipt as managed, so the session is denied (`move_team.py:3140–3164`).
  - QA rigs reset their HOME.
- **Wire:**
  - `PROOF_VERSION` becomes 2;
  - a v1 frame is refused, as `:681–682` already does, and older peers refuse the unknown v2 shape;
  - mixed v1/v2 enablement cannot occur, because enablement ships with v2.
- **Older binary over v2 state:** a 1B binary fails `_strict` on v2 state and denies. That meets RFC §3.5 ("forbid older runtimes over managed state unless proved to refuse it"); pin it with a test.
- **Unchanged:** #4605 and #4939 are untouched, and no new i18n strings are needed.

#### 7. Slice plan

**R1: `feat(mesh): lineage-bound team-follow proofs and anchored re-enrolment` (≤3 h, switch still off).** First edits:

- `team_follow_records.py`: `FollowBaseline`, `FollowGrant` and `Publication` to v2 (domains, `lineage_nonce`, `lineage_id`, anchor, `purpose`).
- `team_follow_publisher.py`: `stage_owner_save` signs `lineage_id`; `_tip` checks it (`:180–200`, `:364–370`).
- `team_follow_adoption.py`:
  - `FollowOffer`, `FollowReceipt` and `ChainState` to v2;
  - `check_offer` (anchor, envelope ×2, `_allow_edit`);
  - `enroll` (new / join / refuse);
  - `observe` (lineage routing, `stale`);
  - `retire` → `retire_unreferenced(root, cid, incarnation)` with the scan under the lock;
  - `accepted_image` and `advanced_receipt`;
  - `PROOF_VERSION`.
- `mobility._retire_moved_follow_chain` calls the locked variant.

**Red-first tests** (`tests/network/test_team_follow_adoption.py`, using the security round-3 rigs):

1. m2b same baseline: re-enrolling after a retire succeeds.
2. m2b new baseline: re-enrolling beside the tombstone succeeds.
3. P1: old seq ≤ anchor → `stale`, chain bytes unchanged, never installed after the gap fills.
4. The MAJOR-7 repro through `handle_frame` from the carrier: L is not denied.
5. The round-3 no-retire control → `ignored`.
6. Old gen-0/gen-3 receipts and the original grant are refused.
7. Anchor below the floor, or equal to it with another id → refused.
8. Join: conflicting anchor → denied; anchor ahead → pending, then adopted.
9. A retire racing an enrol under the lock → not retired.
10. v1 shapes and frames → refused, nothing written. A 1B binary refuses v2 state.
11. An equivocation denial still blocks every lineage.
12. Switch-off parity and the no-import tests stay green.

Each guard gets a single-guard revert that turns red, as security round 2 required.

**R2: reattach of moved-back arrivals (with RFC Slice 2 and the §5 custody epoch).** First edits:

- `move_team._rebind_marker` and the fork marker at `:270–271` gain provenance (`via: move|fork`);
- `restore_bound :2942–2944` returns pending for move markers;
- `team_follow_adoption.interest`, `handle_frame` and `push` carry `reattach` requests and grants;
- a new `adoption.reattach(...)` plus a CAS binding write in `move_team`;
- the HEAD-side issuer reads its own start and move records.

Tests: zero-gesture A→B→A on two disposable relays; a fork never reattaches; a non-HEAD link never sees requests; a stale custody epoch is refused; a crash between the spend and the binding write recovers on re-request; managed turns stay at 0 provider requests while pending.

**Stays off in both:** the switch, `HEAD_DESIGNATION`, `HANDOFF_ORDERING` (`:817–823`) and the production grant issuer.

#### 8. Open questions (each with a recommended answer)

1. **Restate bar (1)?** Proposed wording: "No proof at or below the incarnation's HEAD-signed anchor, or below the home's lineage floor, is ever written; the anchor = HEAD outbox tip is a HEAD-issuer invariant." *Recommend: yes.* The literal "never accepted" cannot be enforced against genuine same-lineage bytes signed after the grant, and should not be.
2. **Should a non-retire denial (equivocation, revoked HEAD) keep blocking the team on that home on every lineage?** *Recommend: yes,* matching today and RFC §2. Recovering from it needs its own operator-approved design.
3. **Should every create grant anchor at the HEAD tip, not just re-enrolments?** *Recommend: yes.* It gives one code path, and fresh sessions start at the current revision.
4. **Is R1 alone enough to meet #5060's enablement condition?** *Recommend:* R1 meets the condition as written. The operator's moved-back goal needs R2. The switch is already gated on `HANDOFF_ORDERING` and custody, which R2 also needs, so require R1 + R2 before enablement.
5. **Add `lineage_nonce` (a format bump), or rely on `seed_receipt` being unique?** *Recommend: the nonce.* The production seed provider is unwired, so `seed_receipt` uniqueness is unproven, and the bump costs nothing while the switch is off.
6. **Use link identity as an audience filter for `reattach` requests?** *Recommend: yes,* limited to confidentiality, and confirmed by the security review. Authority stays end to end.
7. **What to do with v1 disposable state?** *Recommend:* refuse it and never auto-delete it; QA resets HOME.

**Watch during rollout:** counts of `stale` and `ignored` outcomes (replay pressure), denials by reason (any carrier-attributable denial is a stop), how long reattach stays pending and how often it is refused, incarnations per lineage, T6 orphan retirements, and creates refused for "other live lineage". Stop on any managed send without a matching live incarnation, or any old receipt that resolves.
