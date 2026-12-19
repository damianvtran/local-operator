/**
 * The page's one standing view of EVERY waiting ask, and the arrival cue that
 * rises from it (ask revamp, PR 3a; the app's `ask-watch.ts`, same shape).
 *
 * WHY A WATCHER. The conversation screen reads only its own conversation's
 * projection, so a question raised in any other conversation was invisible until
 * the reader opened it (operator report 2026-12-17). The list stream already says
 * how many asks each row has (`asks_open`); a CHANGE in that, a return to the
 * foreground, a reconnect or 30 s of silence becomes one read of `GET /api/asks`
 * (the aggregate the sheet reads), and `stepArrival` — the shared rule — decides
 * what, if anything, to announce.
 *
 * Nothing here decides WHAT is a new ask, how banners merge or how long they stay
 * (`lib/ask-foreground.ts`); this file supplies facts and applies the verdict.
 * A tiny subscribe store, no React: a test drives it with a fake clock and read.
 */
import {
	type ArrivalAsk,
	type ArrivalCue,
	type ArrivalState,
	INITIAL_ARRIVAL_STATE,
	type StreamConnection,
	stepArrival,
	streamLiveness,
} from "./lib/ask-foreground";
import type { PendingAsk } from "./types";

export interface AskWatchSnapshot {
	/** Every ask the last read returned (all conversations, every status). */
	asks: readonly PendingAsk[] | null;
	/** The banner showing, or `null`. */
	cue: ArrivalCue | null;
	/** Bumps on every cue, merged or not: the host keys the auto-hide timer and
	    the announcement off it so a repeat of an identical cue still fires. */
	cueSeq: number;
}

export interface AskWatchDeps {
	/** `GET /api/asks`; rejects on a failed read. */
	read: () => Promise<readonly PendingAsk[]>;
	now: () => number;
	/** The conversation on screen, or `null` (list, inbox, ...). */
	currentSessionId: () => string | null;
	sessionName: (sessionId: string) => string | undefined;
	foreground: () => boolean;
	/** A text field holds the keyboard: the banner shows, nothing buzzes. */
	typing: () => boolean;
	/** One buzz where the device has one; never a sound. Absent on this page: it
	 *  has no settings home for the reader's off switch (see the host). */
	haptic?: (kind: "light" | "warning") => void;
}

const initial = (): AskWatchSnapshot => ({ asks: null, cue: null, cueSeq: 0 });

export function createAskWatch(deps: AskWatchDeps) {
	let snapshot = initial();
	const listeners = new Set<() => void>();
	const set = (next: Partial<AskWatchSnapshot>) => {
		snapshot = { ...snapshot, ...next };
		for (const listener of [...listeners]) listener();
	};
	let arrival: ArrivalState = INITIAL_ARRIVAL_STATE;
	/** The list last seen; `null` = no baseline, so the first read cues nothing.
	 *  It advances while backgrounded too, so coming back replays no backlog. */
	let prev: readonly ArrivalAsk[] | null = null;
	let inflight: Promise<void> | null = null;
	let again = false;
	/** Last ATTEMPT (success or not): a read that finds nothing retries once per
	 *  stall window, not per tick. */
	let lastAttemptAt: number | null = null;
	let epoch = 0;

	const facts = (rows: readonly PendingAsk[]): ArrivalAsk[] =>
		rows.map((row) => ({
			ask_id: row.ask_id,
			session_id: row.session_id,
			session_name: row.session_id === undefined ? undefined : deps.sessionName(row.session_id),
			urgent: row.urgent,
			status: row.status,
			question: String(row.questions?.[0]?.question ?? "").trim(),
		}));

	const apply = (rows: readonly PendingAsk[]): void => {
		const next = facts(rows);
		const verdict = stepArrival(arrival, {
			prev,
			next,
			foreground: deps.foreground(),
			typing: deps.typing(),
			now: deps.now(),
			currentSessionId: deps.currentSessionId(),
		});
		arrival = verdict.state;
		prev = next;
		const cue = verdict.cue;
		set({
			asks: rows,
			cue: cue ?? snapshot.cue,
			cueSeq: cue === null ? snapshot.cueSeq : snapshot.cueSeq + 1,
		});
		if (cue !== null && cue.haptic !== "none") deps.haptic?.(cue.haptic);
	};

	/** Read the aggregate now. Coalesced: a call while one is in flight asks for
	 *  exactly one more after it. Never throws; a failed read leaves the last good
	 *  list and the next trigger retries. */
	const refresh = (): Promise<void> => {
		lastAttemptAt = deps.now();
		if (inflight !== null) {
			again = true;
			return inflight;
		}
		const mine = epoch;
		inflight = (async () => {
			try {
				const rows = await deps.read();
				if (mine === epoch) apply(rows);
			} catch {
				/* Silence is the honest state: the dock says "may be out of date". */
			} finally {
				if (mine === epoch) {
					inflight = null;
					if (again) {
						again = false;
						void refresh();
					}
				}
			}
		})();
		return inflight;
	};

	return {
		subscribe: (listener: () => void) => {
			listeners.add(listener);
			return () => listeners.delete(listener);
		},
		getSnapshot: () => snapshot,
		refresh,
		/** The banner left (swipe, Answer, auto-hide). The ask stays in the count. */
		dismissCue: (): void => {
			arrival = INITIAL_ARRIVAL_STATE;
			if (snapshot.cue !== null) set({ cue: null });
		},
		liveness: (input: { lastFrameAt: number | null; connection: StreamConnection }) =>
			streamLiveness({
				now: deps.now(),
				lastFrameAt: input.lastFrameAt,
				connection: input.connection,
				lastRefreshAt: lastAttemptAt,
			}),
		/** A different relay or a sign-out: nothing seen before applies. */
		reset: (): void => {
			epoch += 1;
			arrival = INITIAL_ARRIVAL_STATE;
			prev = null;
			again = false;
			inflight = null;
			lastAttemptAt = null;
			snapshot = initial();
			for (const listener of [...listeners]) listener();
		},
	};
}

export type AskWatch = ReturnType<typeof createAskWatch>;
