/**
 * The queued-ask vocabulary — the phone's half of the shared copy contract.
 *
 * WHY ONE MODULE. Every ask state (open / answered / timed out / late /
 * declined / dismissed / withdrawn / expired) is spelled in exactly one string
 * per state, and four different places on this surface need to say it: the
 * minimized bar above the composer, the ask card in the sheet, a session row's
 * outstanding chip, and the response card in the transcript. Four call sites
 * each composing its own sentence is how one state grows two wordings — and
 * the wording is the whole feature here, because the user's next action depends
 * on whether an ask is still waiting, already answered, or past its deadline.
 *
 * THE WORDS COME FROM `docs/design/ask-nonblocking.md` §5, verbatim, and that
 * is deliberate rather than lazy: the TUI and the desktop card show the same
 * states, and a reader moving between surfaces must not have to work out
 * whether "delivering" and "sent" mean the same thing. The design states the
 * strings once and puts them in each surface's PR; this file is this surface's
 * copy of that one table.
 *
 * THE SENTENCES NOW LIVE IN `relay.asks.status.*` (the relay SPA's owned
 * catalogue). This module stays pure — it takes the translator as an argument
 * instead of importing the store — so it can still be exercised without a
 * rendered React tree, and every call site resolves the same key the TUI's
 * equivalent names.
 *
 * TWO RULES THE STRINGS ENFORCE, both from §5:
 *
 *  * **No surface may claim a notification that did not happen.** `delivered`
 *    is the runtime's statement that the response rows reached the transcript —
 *    not that a human read anything — so an answered-but-undelivered ask says
 *    "delivering", and only a `delivered` row says "the agent was told".
 *  * **An expiry is not a failure.** The expired line names the remedy ("ask the
 *    agent again") and the card disables its controls without an error register.
 *
 * `open` is not "waiting for you": the agent keeps working while an ask is
 * queued, so the open line says so in as many words ("the agent is
 * continuing"). The one place the phone is allowed to sound like a decision is
 * the minimized bar's count, and that bar is labeled by the design as an ask
 * summary, not a "needs you" badge.
 */
import type { Translator } from "../i18n/keys.gen";
import type { AskQuestion, PendingAsk } from "../types";

/** Defensive check for older wires that carried full question mappings. */
export function isPrivateAskQuestion(item: unknown): boolean {
	if (!item || typeof item !== "object" || Array.isArray(item)) return false;
	const { secret, question_id: questionId } = item as Record<string, unknown>;
	// Match Core's case-sensitive site-id predicate. A populated non-site id
	// (including a malformed one) carries external wording, not our own.
	const site = typeof questionId === "string" && questionId.startsWith("site:v1:");
	return Boolean(secret || (questionId && !site));
}

/** The statuses the wire carries (design §4's frozen `PendingAsk.status`). */
export type AskStatus =
	| "open"
	| "answered"
	| "declined"
	| "timed_out"
	| "late"
	| "dismissed"
	/* The agent retracted the question (design §12): settled, never outstanding. */
	| "withdrawn"
	| "expired";

/** The ink a state line is drawn in. Four states, five readings: `waiting` is
 *  an ask whose deadline has passed locally but which the runtime still reports
 *  `open` — the honest intermediate, never shown as settled. */
export type AskTone = "waiting" | "settled" | "gone" | "attention";

/** Whether the STORE still accepts an answer in this state.
 *
 *  `timed_out` is answerable on the wire: the queue still takes a late answer
 *  and delivers it as a `late` response. The phone's card no longer offers one
 *  there — a lapsed ask (`isLapsed`) is shown read-only — and the runtime's
 *  `asks_open` no longer counts one (#2388); the dock still follows this
 *  predicate, which is what keeps a lapsed-only queue's Dismiss door.
 *  Everything already settled (answered/late/declined/dismissed/withdrawn)
 *  and everything too old to carry (expired) is not answerable.
 */
export function isAnswerable(status: string): boolean {
	return status === "open" || status === "timed_out";
}

/** Whether an ask still belongs in the "outstanding" surfaces — the minimized
 *  bar and the session row's chip. Answered/declined asks leave at once: their
 *  work is done, and keeping them would make the chip a log.
 *
 *  `expired` and `dismissed` are excluded for the same reason as the aggregate
 *  route excludes them (`asks/store.index_asks`): neither can be acted on. */
export function isOutstanding(status: string): boolean {
	return isAnswerable(status);
}

/** Whether an ask's deadline has passed and the agent has gone ahead without
 *  it, so the card shows the question read-only instead of offering options.
 *
 *  THE STATUS ALONE DECIDES, never the phone's clock. The deadline is judged on
 *  the runtime's host: a live runtime folds it on its own tick, and the index
 *  readers (`asks/store.py` `_shown_rows`, behind both the aggregate and a
 *  stopped conversation's screen) re-derive a stale `open` row to `timed_out`
 *  against their own `now`. A phone running minutes ahead would otherwise strip
 *  the controls from an ask the agent is still waiting on (review round 1, R3). */
export function isLapsed(row: PendingAsk): boolean {
	return String(row.status || "open") === "timed_out";
}

/** How many QUESTIONS the outstanding set holds, split by whether they can still
 *  be answered: `waiting` (offered) and `lapsed` (shown read-only).
 *
 *  ONE SPLIT FOR EVERY ENTRY POINT (design round 1, D1): the dock, the header
 *  and the sheet's title all called a lapsed question "waiting", the most
 *  prominent marks on a stopped conversation's screen stating a live decision
 *  above a card that says there is none. */
export function questionTally(rows: PendingAsk[] | undefined | null): {
	waiting: number;
	lapsed: number;
} {
	let waiting = 0;
	let lapsed = 0;
	for (const row of outstandingAsks(rows)) {
		const count = Array.isArray(row.questions) ? row.questions.length : 0;
		if (isLapsed(row)) lapsed += count;
		else waiting += count;
	}
	return { waiting, lapsed };
}

/** The one line a lapsed ask (`isLapsed`) states.
 *
 *  Says what is true in every timeout notice the agent receives (design round 1,
 *  D3): it may use its recommended option or its best judgment, and a secret ask
 *  has no default at all ("do not run anything that needed it"), so "took its
 *  default" claimed more than the agent was told. "Timed out", Ben's word and
 *  the badge's, byte-identical to the desktop's `ASK_STATUS_COPY.timed_out` and
 *  the TUI card title (#2481 design D2): one state, one name on every surface.
 *
 *  The two keys stay separate because the collapsed card's badge prints only
 *  the state word, while the state line prints the full sentence. */

/** Whether an ask's conversation is DEAD — every op on it is a terminal refusal.
 *
 *  THE TWO FIELDS ARE NOT INTERCHANGEABLE, and reading one alone has now caused
 *  a bug in each direction. `durable: false` says nothing will ever READ an
 *  answer (the transcript is gone); `runtime_live: false` says nothing can be
 *  DELIVERED to it right now. A live conversation with no transcript is both
 *  false, yet answering it works — the route's cold arm is scoped
 *  `not _session_is_live(...)`, so a live row never reaches the refusal — and a
 *  non-durable row that is merely cold is refused. Only the conjunction is the
 *  state the route answers with `ask_session_gone`, so this is the ONE
 *  predicate the card's pre-emptive terminal state, the sheet's cold strip and
 *  its `open` control all share.
 *
 *  `runtime_live !== true` rather than `=== false`: the route's own test is
 *  "not live", so an absent field (an older daemon) belongs on the same side as
 *  a false one. Absent `durable` is NOT dead — a reader must never withdraw an
 *  affordance it cannot vouch against. */
export function isDeadConversation(row: PendingAsk): boolean {
	return row.durable === false && row.runtime_live !== true;
}

/** How long until this ask's deadline, in milliseconds — negative once past.
 *  Epoch MILLISECONDS on both sides (`created_at`/`expires_at` are `now_ms()`),
 *  unlike the seconds-based `formatRelative`. */
export function remainingMs(row: PendingAsk, nowMs: number): number {
	const expires = Number(row.expires_at) || 0;
	return expires - nowMs;
}

/** A deadline as a short span: `42 m`, `3 h`, `2 d`.
 *
 *  Spaced units, matching §5's own spelling ("expires in 42 m") rather than
 *  `formatElapsed`'s compact TUI durations: this is a countdown a thumb reads at
 *  a glance, not an elapsed-time column that has to line up in a table. The
 *  boundaries are chosen so the number never reads as more precise than it is —
 *  minutes under 90, hours under 48, days after that.
 */
export function durationLabel(ms: number, t: Translator): string {
	const seconds = Math.floor(ms / 1000);
	/* SUB-SECOND IS NOT NOTHING (agent review round 1, N1). This returned ""
	   for a deadline inside the next second, so the open line read "expires in"
	   with no value at all — a sentence whose whole point is the number. The
	   floor is stated as the bound it is rather than rounded to "1 m", which
	   would claim a minute that has already nearly passed. */
	/* A deadline already past is the caller's other branch (""), not a countdown. */
	if (ms <= 0) return "";
	if (seconds < 60) return t("relay.asks.duration.less_than_minute");
	if (seconds < 90 * 60) return t("relay.asks.duration.minutes", { count: Math.floor(seconds / 60) });
	const hours = seconds / 3600;
	if (hours < 48) return t("relay.asks.duration.hours", { count: Math.floor(hours) });
	return t("relay.asks.duration.days", { count: Math.floor(hours / 24) });
}

/** The rows in the order every ask surface should show them: the ask the CHIP
 *  NAMES first, then the wire's own order.
 *
 *  WHY THE ORDER IS THE CLIENT'S TO DECIDE (UX round 1, U8). The chip names the
 *  head ask, and the published list leads with the NEWEST — so tapping a chip
 *  that says "Which sequencing…" opened a sheet whose first card was a different
 *  question, with the named one below the fold. A thumb arrives expecting what
 *  it just read. The design's A2 addendum already names this divergence and its
 *  fix ("a later PR may make the list lead with the oldest too"); this is that
 *  fix, applied where the reader stands, with no wire change.
 *
 *  THE LIFTED ROW IS `dockAsk`, NOT `headAsk` (agent review round 2, N2): with
 *  nothing open, the chip names the first still-answerable TIMEOUT (U7's fix),
 *  so lifting only the open-ask head left the two surfaces naming different rows
 *  in exactly the state U7 exists for. One rule, both callers. */
export function orderedForDisplay(rows: PendingAsk[] | undefined | null): PendingAsk[] {
	const list = Array.isArray(rows) ? rows : [];
	const first = dockAsk(list);
	if (first === null) return [...list];
	return [first, ...list.filter((row) => row.ask_id !== first.ask_id)];
}

/** The one line a queued ask's own state is stated in (§5's shared copy).
 *
 *  `nowMs` is the CLIENT's clock and the countdown is rendered from it, per §5 —
 *  the phone may be minutes away from the runtime's clock, and a countdown the
 *  server computed at push time would freeze at whatever it said then. */
export function askStateLine(
	row: PendingAsk,
	nowMs: number,
	t: Translator,
): { text: string; tone: AskTone } {
	const status = String(row.status || "open");
	const left = remainingMs(row, nowMs);
	switch (status) {
		case "open": {
			if (left <= 0) {
				/* Past the deadline on the PHONE's clock while the runtime's side
				   still says open: a live runtime folds on its own ≤60s tick, and a
				   stopped one is re-derived by the index readers, so this is the
				   fold's race window or a phone clock running ahead. Either way the
				   ask is still answerable, and claiming "expires in 0 m" would be
				   untrue. */
				return {
					text: t("relay.asks.status.queued_deadline_passed"),
					tone: "attention",
				};
			}
			return {
				text: t("relay.asks.status.queued", { duration: durationLabel(left, t) }),
				tone: "waiting",
			};
		}
		case "answered":
			/* `delivered` is the runtime's own statement that the response rows
			   exist in the transcript; until then the honest word is "delivering"
			   (see the module note). */
			return row.delivered
				? { text: t("relay.asks.status.answered"), tone: "settled" }
				: { text: t("relay.asks.status.delivering"), tone: "settled" };
		case "late":
			return { text: t("relay.asks.status.late"), tone: "settled" };
		case "declined":
			return { text: t("relay.asks.status.declined"), tone: "settled" };
		case "dismissed":
			return { text: t("relay.asks.status.dismissed"), tone: "gone" };
		case "withdrawn":
			/* DESIGN §12's state word; the settled register here names the ACTOR —
			   the agent retracted, the user did not (design review round 1, D2).
			   Like `dismissed`, the ask is over with nothing to send; unlike it,
			   the asker retracted the question rather than the user. */
			return { text: t("relay.asks.status.withdrawn"), tone: "gone" };
		case "expired":
			return {
				text: t("relay.asks.status.expired"),
				tone: "gone",
			};
		case "timed_out":
			return { text: t("relay.asks.status.timed_out"), tone: "gone" };
		default:
			/* A status from a newer runtime. Passing it through as its own word is
			   the same rule the projects sheet follows for an unknown project
			   status: an unknown state must not be silently rendered as a known
			   one, and it must not crash the card either. */
			return { text: status.replace(/_/g, " "), tone: "waiting" };
	}
}

/** The catalogue key for a DISMISSED row's reason line, or `undefined`.
 *
 *  SA-D8 (design §17): a dismissal before the ask's deadline keeps a settled row,
 *  and the row states WHY the ask was put away — `dismissed` alone cannot tell
 *  "you already replied in the conversation" from "you stopped waiting". The
 *  keys are the ones the dismissal receipt already ships (#2841's
 *  `relay.ask.dismiss.receipt_moot` / `receipt_answered_in_chat`), read through
 *  the runtime catalogue so the card's line is translated like every other
 *  `relay.ask.*` sentence on this surface.
 *
 *  `undefined` has two meanings and both render the row's ordinary state line:
 *  a row that is not dismissed, and a dismissal recorded by a runtime that kept
 *  no reason. Neither may be given a reason it never recorded. */
export type DismissedReasonKey =
	| "relay.ask.dismiss.receipt_moot"
	| "relay.ask.dismiss.receipt_answered_in_chat";

export function dismissedReasonKey(
	row: PendingAsk | null | undefined,
): DismissedReasonKey | undefined {
	if (String(row?.status || "") !== "dismissed") return undefined;
	switch (String(row?.dismissed_reason || "")) {
		case "moot":
			return "relay.ask.dismiss.receipt_moot";
		case "answered_in_chat":
			return "relay.ask.dismiss.receipt_answered_in_chat";
		default:
			return undefined;
	}
}

/** A fold of one conversation's published ask rows (id and status), for "did
 *  this conversation's ask population change?".
 *
 *  WHY IT EXISTS (#2388). The list frame's `asks_open` cannot say it for a
 *  lapsed ask: a timed-out ask is no longer counted, so dismissing it, or
 *  answering it late, leaves the count at 0 before and after. The row list on
 *  the conversation's own projection does move, so the open asks sheet re-reads
 *  on this signature as well as on the list frame's. Order-insensitive, like
 *  `asksPopulationSignature`, so a re-rank is not a change. */
export function askRowsSignature(rows: PendingAsk[] | undefined | null): string {
	if (!Array.isArray(rows)) return "";
	return rows
		.map((row) => `${row?.ask_id}:${row?.status}`)
		.sort()
		.join(",");
}

/** The asks worth showing on the outstanding surfaces, newest first (the wire's
 *  own order is open-first newest-first — `index_asks`' sort — and this keeps a
 *  single order rather than re-ranking). */
export function outstandingAsks(rows: PendingAsk[] | undefined | null): PendingAsk[] {
	if (!Array.isArray(rows)) return [];
	return rows.filter((row) => isOutstanding(String(row?.status || "open")));
}

/** The ask the bar should NAME: the oldest OPEN ask, or — when nothing is open
 *  — the first still-answerable one (a timed-out ask is answerable, §5).
 *
 *  WHY THE FALLBACK (UX round 1, U7). With only a timed-out ask left, the bar
 *  said "? 1 question waiting" with no preview at all: the count includes the
 *  answerable timeout while the preview did not, so the one state R7 keeps
 *  answerable was also the one state that named nothing. The head rule is
 *  unchanged where an open ask exists. */
export function dockAsk(rows: PendingAsk[] | undefined | null): PendingAsk | null {
	const head = headAsk(rows);
	if (head !== null) return head;
	const outstanding = outstandingAsks(rows);
	return outstanding.length > 0 ? outstanding[0] : null;
}

/** The HEAD ask: the first WAITING ask in queue order (`compareWaiting`).
 *
 *  Deliberately NOT `rows[0]`. The published list leads with the NEWEST open
 *  ask, while a bar that jumped to each new arrival would move under the user's
 *  finger mid-tap; the design names this divergence (§4's A2 addendum). It was
 *  the OLDEST open ask until the operator's 2026-12-17 order ruling ("urgent
 *  first, then nearest deadline, then oldest"), which the phone app already
 *  follows, so the bar here and there lead with the same ask.
 *  A `timed_out` ask is not a head: it is still answerable but it is no longer
 *  the thing the agent is waiting on, so the bar's count and its headline must
 *  not be built from it.
 */
export function headAsk(rows: PendingAsk[] | undefined | null): PendingAsk | null {
	return waitingAsks(rows)[0] ?? null;
}

/* ------------------------------------------------------------------ */
/* THE SHARED ASK RULES (ask revamp, PR 3a)                            */
/*                                                                     */
/* Ports of `src/features/session/asks.ts` in local-operator-mobile —  */
/* the app's copy is canonical, and `ask-rules.vectors.json` (vendored */
/* beside this file, pinned in `parity-sources.json`) is the one case  */
/* list both run. Change a rule there first, then re-vendor.           */
/* ------------------------------------------------------------------ */

/** Whether an ask is WAITING on someone. Narrower than `isOutstanding` above,
 *  which keeps a timed-out row on screen so its Dismiss stays reachable: a
 *  timed-out ask is settled by its deadline and counts for nothing (operator
 *  ruling 2026-12-17). */
const isWaiting = (row: { status?: unknown } | null | undefined): boolean =>
	String(row?.status || "open") === "open";

/** What the queue order reads: narrower than `PendingAsk` so the shared vectors
 *  run the same function over bare rows. */
export type AskOrderFacts = Pick<
	PendingAsk,
	"ask_id" | "created_at" | "expires_at" | "urgent" | "status"
>;

/** The queue order: urgent first, then the nearest deadline, then the oldest.
 *  An ask with no deadline (`expires_at` 0 or absent) sorts AFTER every dated
 *  one; remaining ties break by `ask_id`. A deadline already past still sorts by
 *  its date: the runtime, not this clock, decides when it stops waiting. */
export function compareWaiting(a: AskOrderFacts, b: AskOrderFacts): number {
	if (Boolean(a.urgent) !== Boolean(b.urgent)) return a.urgent ? -1 : 1;
	const aDeadline = Number(a.expires_at) > 0 ? Number(a.expires_at) : Infinity;
	const bDeadline = Number(b.expires_at) > 0 ? Number(b.expires_at) : Infinity;
	if (aDeadline !== bDeadline) return aDeadline < bDeadline ? -1 : 1;
	const aCreated = Number(a.created_at) || 0;
	const bCreated = Number(b.created_at) || 0;
	if (aCreated !== bCreated) return aCreated < bCreated ? -1 : 1;
	const aId = String(a.ask_id);
	const bId = String(b.ask_id);
	return aId < bId ? -1 : aId > bId ? 1 : 0;
}

/** The asks still WAITING, in queue order. Nothing else is in it. */
export function waitingAsks<T extends AskOrderFacts>(
	rows: readonly T[] | undefined | null,
): T[] {
	if (!Array.isArray(rows)) return [];
	return rows.filter(isWaiting).sort(compareWaiting);
}

/** THE count: how many asks are waiting. One number for the dock, the session
 *  row chip, the bell badge and the sheet title (design spec §2). It counts
 *  ASKS — the unit `asks_open` carries — never the questions inside them. */
export function waitingCount(rows: readonly AskOrderFacts[] | undefined | null): number {
	return waitingAsks(rows).length;
}

/** The sheet title as a key plus its number (no English here); derived from the
 *  waiting asks only, so answered or timed-out rows read `caught_up`. */
export type AskSheetTitle = { key: "waiting"; count: number } | { key: "caught_up" };

export function askSheetTitle(rows: readonly AskOrderFacts[] | undefined | null): AskSheetTitle {
	const count = waitingCount(rows);
	return count > 0 ? { key: "waiting", count } : { key: "caught_up" };
}

/** What the sheet does after an ask settles: step to `askId`, or — nothing left
 *  waiting — caught up. `remaining` counts the asks still waiting. */
export type AdvanceAfterSettle =
	| { kind: "next"; askId: string; remaining: number }
	| { kind: "caught_up" };

/** The WAITING ask after `settledId` in queue order, wrapping to the first. The
 *  settled ask keeps its place by its own facts, so the list may be passed from
 *  before or after the settle; an id not in the list steps to the head. */
export function advanceAfterSettle(
	rows: readonly AskOrderFacts[] | undefined | null,
	settledId: string,
): AdvanceAfterSettle {
	const list = Array.isArray(rows) ? rows : [];
	const ring = list
		.filter((row) => row.ask_id === settledId || isWaiting(row))
		.sort(compareWaiting);
	const at = ring.findIndex((row) => row.ask_id === settledId);
	const waiting = ring.filter((row) => row.ask_id !== settledId);
	if (waiting.length === 0) return { kind: "caught_up" };
	const next = ring.slice(at + 1).find((row) => row.ask_id !== settledId) ?? waiting[0];
	return { kind: "next", askId: next.ask_id, remaining: waiting.length };
}

/** Every recommended row of a question, as indexes into its `options`.
 *
 *  A multi-select may recommend several rows, which the wire carries as
 *  `recommended_all` beside the unchanged int `recommended` (the first pick).
 *  A runtime or stored row without the set replays as the one row it always
 *  showed. Validated, never clamped: a non-integer or negative index badges
 *  nothing rather than a different row than the model meant. */
export function recommendedRows(question: AskQuestion): number[] {
	const all = question.recommended_all;
	if (Array.isArray(all) && all.length > 0) {
		return all.filter((row): row is number => Number.isInteger(row) && row >= 0);
	}
	const one = question.recommended;
	return typeof one === "number" && Number.isInteger(one) && one >= 0 ? [one] : [];
}

/** The questions still to answer on this ask: the ones the log does not hold and
 *  the legacy draft has not taken. Mirrors `render.mirror_card`'s rule, because
 *  a phone that offered a question another surface already drafted would collect
 *  a second answer to it. */
export function unansweredQuestions(row: PendingAsk): AskQuestion[] {
	const questions = Array.isArray(row.questions) ? row.questions : [];
	const taken = new Set(Object.keys(row.answers ?? {}));
	for (const id of row.draft_question_ids ?? []) taken.add(String(id));
	return questions.filter((q) => !taken.has(String(q?.id || "")));
}

/** The labels chosen for one question, as the answer map holds them. A secret
 *  answer holds the KEY the runtime stored (`[<key>]`), never the value — this
 *  renders that key, so the card can say which credential was supplied without
 *  ever having held it. */
export function answerLabels(row: PendingAsk, questionId: string): string[] {
	const value = row.answers?.[questionId];
	return Array.isArray(value) ? value.map((v) => String(v)) : [];
}

/** Which surface settled this ask, when another one beat this phone to it
 *  (§4's single-winner rule: the loser is told "already answered by <surface>").
 *  Empty when the runtime did not say — an older core, or a settlement this
 *  phone made itself. */
export function answeredBySurface(row: PendingAsk): string {
	const by = row.answered_by;
	if (!by) return "";
	const surface = by.surface;
	return typeof surface === "string" ? surface : "";
}

/** The whole response as one line per question — what the response card shows
 *  behind its disclosure, and what a session row's summary would use. */
export function answeredPairs(
	questions: AskQuestion[] | undefined,
	answers: Record<string, string[]> | undefined,
): { question: string; answer: string }[] {
	const list = Array.isArray(questions) ? questions : [];
	const map = answers ?? {};
	return list.map((q) => {
		const chosen = Array.isArray(map[String(q?.id || "")]) ? map[String(q.id)] : [];
		return {
			question: String(q?.question || ""),
			answer: chosen
				.map((label) => {
					const option = (q.options ?? []).find((o) => o.label === label);
					return option?.description ? `${label} — ${option.description}` : label;
				})
				.join(" · "),
		};
	});
}

/** How many questions an ask still has to answer — the bar's count and the
 *  card's "Question 1 of 3" both read it, so they agree by construction. */
export function questionProgress(row: PendingAsk): { index: number; total: number } {
	const total = Array.isArray(row.questions) ? row.questions.length : 0;
	const done = Math.max(0, total - unansweredQuestions(row).length);
	return { index: Math.min(done, Math.max(0, total - 1)), total: Math.max(1, total) };
}

/** The projection's BLOCKING pending request, with the legacy ask mirror
 *  removed (design §4's client rule N3).
 *
 *  For one release a queued ask is ALSO published as today's single-slot
 *  `pending` card, so an old client can still see and answer it. A client that
 *  has the `asks` field must IGNORE that card when its `kind` is `"ask"` —
 *  otherwise the same ask renders twice (the mirror card *and* the queued row)
 *  and a card the user answers is a second answer the queue refuses.
 *
 *  The presence of `asks` IS the capability proxy (§4): the field exists
 *  exactly while the runtime publishes queued asks, so `undefined` means "this
 *  runtime predates them" and the mirrored card is then the only view of the
 *  ask — which is precisely the case the mirror exists for. */
export function blockingPending<T extends { kind: string }>(
	pending: T | null | undefined,
	asks: unknown,
): T | null {
	if (pending == null) return null;
	if (asks !== undefined && pending.kind === "ask") return null;
	return pending;
}

/** Whether anything in the above-composer slot will actually DRAW: the
 *  blocking card, or the minimized ask dock.
 *
 *  WHY THIS IS NOT `blockingPending` ALONE (QA round 4, Q-R4-1). A runtime that
 *  publishes `asks` mirrors its queued ask into `pending`, and `blockingPending`
 *  correctly resolves that mirror to no card — but the same state still draws
 *  the 32 px dock (`components/ask-dock.tsx`) in the slot. The composer's skill
 *  tray caps itself in COLUMN units, and the cap has to yield to the slot
 *  exactly when the slot has something in it: two rows when the card or the
 *  dock is on screen (D5's ask row, restored), the 45 % cap only when the
 *  mirror is EMPTY and nothing draws (m8/U8's case).
 *
 *  THE DOCK'S GATE IS `outstandingAsks`, the same predicate `AskDock` returns
 *  null on — one rule, so this cannot disagree with what the slot shows.
 */
export function aboveComposerOccupied<T extends { kind: string }>(
	pending: T | null | undefined,
	asks: PendingAsk[] | undefined | null,
): boolean {
	return blockingPending(pending, asks) != null || outstandingAsks(asks).length > 0;
}
