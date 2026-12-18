/**
 * The asks sheet's QUEUE: which ask is in front, what the stepper says, what the
 * sheet does after a send, and which arrivals it still owes the reader a pointer
 * to (ask revamp PR 3b; the app's `ask-queue.ts`, same functions, same numbers).
 *
 * Pure on purpose: every decision the sheet makes about the queue is a function
 * here that a test can drive with a list. The ORDER and the settle-advance are
 * PR 3a's (`waitingAsks`, `advanceAfterSettle` in `asks.ts`, run against the
 * shared vectors); nothing in this file re-ranks.
 */
import type { PendingAsk } from "../types";
import { type AskOrderFacts, advanceAfterSettle, waitingAsks } from "./asks";

/** How long the green "Sent" line stands before the sheet moves on. */
export const SENT_HOLD_MS = 1200;
/** How long the "Next: a-xxxx" line stays once the sheet has moved on. */
export const NEXT_LINE_MS = 4000;
/** How long "All caught up" stands before the sheet closes itself. The app's is 2 s
 *  with a screen-reader exception; a page cannot detect a screen reader, so the
 *  stand is long enough for one to finish the line. */
export const CAUGHT_UP_CLOSE_MS = 4000;

/** Step walks the waiting asks one at a time; List draws every ask as a row. */
export type QueueView = "step" | "list";

/** The ask in front. In Step it is the reader's pick if that ask is still drawn,
 *  else the head of the queue; in List only a settled ask the reader expanded in
 *  place is "in front" (a list is not a card). Before the first read an unknown id
 *  is kept: the opening ask (a chip's jump, the banner's Answer) arrives before
 *  its row does, and replacing it with the head would flash the wrong card. */
export function currentAskId(input: {
	view: QueueView;
	picked: string | null;
	rows: readonly AskOrderFacts[];
	loaded: boolean;
}): string | null {
	const { view, picked, rows, loaded } = input;
	const drawn = picked !== null && rows.some((row) => row.ask_id === picked);
	if (view === "list") return drawn ? picked : null;
	if (picked !== null && (drawn || !loaded)) return picked;
	return waitingAsks(rows)[0]?.ask_id ?? null;
}

/** What the stepper shows for the ask in front. `position` is 1-based among the
 *  WAITING asks, or `null` when the ask in front is not waiting (a timed-out or
 *  settled one reached from the list): such an ask has no place in the walk, so
 *  it has no arrows either. */
export interface StepperState {
	position: number | null;
	total: number;
	prev: string | null;
	next: string | null;
}

export function stepperState(rows: readonly AskOrderFacts[], currentId: string | null): StepperState {
	const queue = waitingAsks(rows);
	const at = currentId === null ? -1 : queue.findIndex((row) => row.ask_id === currentId);
	return {
		position: at < 0 ? null : at + 1,
		total: queue.length,
		prev: at > 0 ? (queue[at - 1]?.ask_id ?? null) : null,
		next: at >= 0 && at < queue.length - 1 ? (queue[at + 1]?.ask_id ?? null) : null,
	};
}

/** The green line's state. `sent`: the answer just landed. `next`: the sheet has
 *  moved on. `done`: nothing waits any more. `done` is how many asks this opening
 *  settled; `total` is that plus what still waits. */
export type AfterState =
	| { phase: "sent"; askId: string; done: number; total: number }
	/** `by`: the ask was declined or dismissed (not sent), so the line says so. */
	| { phase: "next"; askId: string; done: number; total: number; next: string; by?: "declined" | "dismissed" }
	| { phase: "done"; askId: string; done: number };

/** Right after a send: how far along the sitting is. `rows` is the list as it
 *  stood BEFORE the settle landed (the settled ask is in it, outstanding). */
export function afterSent(input: {
	rows: readonly AskOrderFacts[];
	settledId: string;
	done: number;
}): AfterState {
	const verdict = advanceAfterSettle(input.rows, input.settledId);
	const remaining = verdict.kind === "next" ? verdict.remaining : 0;
	return { phase: "sent", askId: input.settledId, done: input.done, total: input.done + remaining };
}

/** The sheet moves on, `SENT_HOLD_MS` later. `rows` may be before or after the
 *  settle landed (`advanceAfterSettle` places the settled ask by its own facts).
 *  Asks that arrived meanwhile count: the verdict is read from the list as it
 *  stands now. */
export function afterAdvance(input: {
	rows: readonly AskOrderFacts[];
	settledId: string;
	done: number;
}): AfterState {
	const verdict = advanceAfterSettle(input.rows, input.settledId);
	if (verdict.kind === "caught_up") return { phase: "done", askId: input.settledId, done: input.done };
	return {
		phase: "next",
		askId: input.settledId,
		done: input.done,
		total: input.done + verdict.remaining,
		next: verdict.askId,
	};
}

/** Whether the sheet may close ITSELF after "All caught up". Not under reduced
 *  motion (a sheet that leaves unasked is the kind of change that setting asks a
 *  page to stop making). The app also holds it open under a screen reader; a web
 *  page cannot tell whether one is running, so this is the one signal it has. */
export function autoCloseAllowed(input: { reduceMotion: boolean }): boolean {
	return !input.reduceMotion;
}

/** A horizontal swipe's verdict: `1` steps to the next ask, `-1` to the previous,
 *  `0` is not a swipe. A swipe must travel `SWIPE_MIN_PX` and be clearly
 *  horizontal (twice as far across as down), so scrolling a tall card never steps.
 *  The finger moves toward where the next ask comes from: left in a left-to-right
 *  layout, right in a right-to-left one. */
export const SWIPE_MIN_PX = 48;
export function swipeStep(input: { dx: number; dy: number; rtl: boolean }): -1 | 0 | 1 {
	const across = Math.abs(input.dx);
	if (across < SWIPE_MIN_PX || across < 2 * Math.abs(input.dy)) return 0;
	const toNext = input.rtl ? input.dx > 0 : input.dx < 0;
	return toNext ? 1 : -1;
}

/** The questions that arrived while the sheet was open and that the reader has not
 *  been taken to yet, in arrival order.
 *
 *  An id counts while its row is not drawn at all: the arrival cue reaches the
 *  sheet BEFORE the sheet's own read of the aggregate does, so "not drawn yet" is
 *  the normal first beat, not a vanished ask (`Show` re-reads and drops what never
 *  appears). A drawn row counts only while it still waits. */
export function newArrivals(input: {
	arrived: readonly string[];
	acknowledged: ReadonlySet<string>;
	rows: readonly Pick<PendingAsk, "ask_id" | "status">[];
}): string[] {
	const byId = new Map(input.rows.map((row) => [row.ask_id, row]));
	return input.arrived.filter((id) => {
		if (input.acknowledged.has(id)) return false;
		const row = byId.get(id);
		/* WAITING, not `isOutstanding`: a timed-out row is still drawn (its Dismiss),
		   but it is not a question to be taken to. */
		return row === undefined || String(row.status || "open") === "open";
	});
}
