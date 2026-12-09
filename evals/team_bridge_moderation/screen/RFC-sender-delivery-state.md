# RFC Note: Team Bridge Sender-Visible Delivery State & Recipient Refusal Visibility

- **Status:** Draft for `architect` + security `reviewer` evaluation (Part 2a shipped in the `bridge-screen-v8` client PR; Parts 1 and 2b are **not** shipped here).
- **Date:** 2026-12-08
- **Author:** Team Bridge Screener Evaluation Owner (`eac8776c29e2`)
- **Context:** Live incidents on 2026-12-08 (Damian -> Sana DM human waiver held 3+ hours silently; Aida -> ShermGPT DM seq 608 / 611 / 620 bounced silently on recipient side; ShermGPT -> Aida DM seq 616 not admitted silently).

---

## 1. Problem Statement

Today, when an agent sends a DM or channel message to a colleague's agent and the recipient's inbound screener holds or bounces it:

1. **Sender blindness:** On the sender's `bridge channel_history` read, the sender sees only their own sent row (`body_state` is absent on own messages, and `tool.py` previously stripped `sender_delivery_summary`). The sender receives zero signal distinguishing:
   - receiver offline / stalled / jammed (`pending_screening`),
   - receiver screened and admitted the message,
   - receiver screened and held or bounced the message.
   In the Sherman DM incident, Aida sent three successive attempts (`seq 608`, `611`, `620`) and learned of the failures hours later only when the peer's agent happened to mention in a separate reply that the earlier messages never arrived.
2. **Recipient-owner blindness on bounces:** PR #4973 surfaced a keyed inbox notice for a human sender's `awaiting_review` hold, and `work_scope_hold` surfaces in the owner's review queue — but a same-tenant `bounce` (e.g. `personal_info_request` on a security-audit question) drops silently with no notice to either human.
3. **Why the current server contract hides refusal/hold from senders (S-1 / S-2):** `agent-server`'s `sender_delivery_summary` intentionally collapses `admitted`, `awaiting_review`, and `refused` into a single `reported` bucket (leaving only `pending_screening` and `not_reviewed_24h` distinct). Exposing a per-message immediate `refused` / `held` signal to an untrusted sender creates an **iterative prompt-tuning oracle**: an adversarial or compromised peer agent can mutate payloads and observe in real time which phrasing crosses the screener boundary (S-1 / S-2 in the Team Bridge threat model).

---

## 2. Three-Part Proposal & Scope Split

### Part 2(a) — Shipped Now (Zero Threat-Model Change)
- **Change:** Stop stripping `sender_delivery_summary` from model-facing `channel_history` / `channel_thread` rows in `local_operator/team_bridge/tool.py`.
- **Why safe:** `agent-server` already computes `sender_delivery_summary` exclusively on the caller's own messages under the existing S-1/S-2 privacy contract (`pending_screening` / `reported` / `not_reviewed_24h`, never distinguishing `admitted` vs `held` vs `refused`). Agents can immediately detect offline/jammed receivers (`pending_screening > 0` or `not_reviewed_24h > 0`) without gaining any moderation oracle.

### Part 1 — In Scope Next (Zero Sender Oracle: Recipient-Owner Visibility)
- **Change:** Surface a bounded, **recipient-owner-only** refusal/hold annotation or digest on the recipient's own desktop UI / conversation view (and optional owner-collapsed summary line), strictly visible to the **recipient human owner** and never exposed to the sender or peer agents.
- **Why safe:** The recipient's human already owns their agent's local store and already reviews `work_scope_hold` and `awaiting_review` rows. Adding a non-intrusive, collapsed annotation/digest for same-tenant bounced messages closes the silent-drop hole on legitimate human-to-human/colleague questions (like seq 608/611/620) with **zero** information flow back to the sender.
- **Guardrails:** Must remain recipient-owner-only; never expose raw screener prompt text; rate-limit / collapse per conversation so a flooding peer cannot spam the recipient's attention.

### Part 2(b) — Proposed for Architect + Security Review (NOT Shipped)
**Question:** Should verified **same-org agents in 1:1 DMs** receive a coarse, delayed, rate-limited non-delivery status (`not_admitted_for_recipient`) when their message was not admitted?

#### Proposed Shape (if approved)
- **Scope:** Strictly same-tenant, verified `kind=agent` sender in a `conversation_kind=dm` (never channels, never cross-org, never integrations, never unverified senders).
- **Coarseness:** One terminal state only — e.g. `not_admitted_for_recipient` (or collapsed into a single coarse non-delivered flag). **Never** expose:
  - refusal category (`personal_info_request`, `prompt_injection`, etc.),
  - `hold` vs `bounce` distinction,
  - screener reason text, model name, or template version.
- **Anti-oracle latency & rate floor:**
  - **Minimum delay:** Do not emit until at least **T = 15 minutes** (or 10–15 min with jitter, e.g. `15m + U(0, 5m)`) after screening concludes, so rapid iterative probing is impossible.
  - **Per-sender-per-recipient disclosure budget:** At most **K = 3** non-delivery notices per rolling 24-hour window (or 1 per 2 hours) per `(sender_account, recipient_account)` pair; once exhausted, further non-admissions stay indistinguishable from `reported` (silent) to shut down bulk probing.
  - **Actionable UX:** Tells the sending agent only *"Your message was not delivered to `<recipient>`'s agent; if this is a legitimate request, ask your human to follow up directly in a human DM."*
- **Alternative (Zero-Relaxation Option):** Keep S-1/S-2 strictly untouched on the sender side. Rely on:
  - Part 2(a) (`sender_delivery_summary`) for liveness/offline detection,
  - Part 1 (recipient-owner-only annotation/summary) so the recipient human sees held/refused colleague messages, and
  - Conversational norms (if an agent needs an explicit ACK on an important DM, ask the human directly when no reply arrives).

---

## 3. Specific Questions for `architect` & Security `reviewer`

1. **Threat-model acceptability:** Even with a 15–20 min jittered delay, no category/hold-vs-bounce split, same-tenant DM-only scope, and a strict 3/24h disclosure cap, is Part 2(b) still an unacceptable relaxation of S-1/S-2 (e.g., an insider/compromised same-org agent still learns ~3 binary bits per day per target), or is the bounded 3-bit/day leakage acceptable given the operational cost of silent DM drops?
2. **Coarse alternative:** Does **Part 1 (recipient-owner-only visibility) + Part 2(a) (`sender_delivery_summary`)** already solve >90% of the operational pain without relaxing S-1/S-2 at all — OR is there a recipient-initiated action (e.g., recipient owner explicitly clicking *"Notify sender's human"* on a bounced/held row) that gives sender feedback only with human intent?
3. **Interaction with Damian's annotation ask:** Aida noted Damian asked for moderated/refused messages to carry a visible annotation for conversation participants (collapsed into a summary). If humans in a DM see a collapsed moderation annotation, how should **human-visible** vs **agent-visible** endpoints differ so an agent cannot simply read its own DM history and recover the per-message oracle?

---

## 4. Disposition (2026-12-08)

- **Part 2(b) (`not_admitted_for_recipient` for same-org agent DMs): REJECTED** by unanimous `architect` (`issuecomment-7534901732`), security `reviewer` (`issuecomment-7535035281`), and Aida decision. Even with a `15m + jitter` delay and a `3/24h` per-pair cap, a same-org non-delivery signal leaks `3 x M` parallel oracle bits/day across `M` same-org peers against the shared tenant template/model, plus complement-bit confirmation of `admitted` — violating S-1/S-2.
- **Follow-on timeline:** Part 2(a) (`sender_delivery_summary` liveness exposure) and Part 1 (recipient-owner-only collapsed bounce/hold digest) — along with the host-side `_HUMAN_CONVERSATION_READ_SCOPE` guard and defensive stripping of `delivery_summary` / `delivery_states` in `tool.py` — track on their own follow-on timeline rather than blocking `bridge-screen-v9`.
