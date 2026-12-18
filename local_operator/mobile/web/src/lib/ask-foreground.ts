/**
 * What the page says while it is in front: the arrival cue for a new ask, and the
 * stall check on the stream that would deliver it. A port of
 * `src/features/session/ask-foreground.ts` in local-operator-mobile (the app's
 * copy is canonical; ask revamp, operator rulings 2026-12-17).
 *
 * ONE RULE SET. Two implementations of "when does a question announce itself" is
 * how the app and this page drift, so both run `ask-rules.vectors.json` (vendored
 * beside this file, pinned in `parity-sources.json`). A rule changes in the app
 * first, together with the vectors; this file follows.
 *
 * THE SHEET NEVER OPENS BY ITSELF: a cue is a banner, a count and (maybe) a
 * buzz — nothing here returns an "open" verdict. Everything user-visible comes
 * back as a catalogue KEY (`titleKey`) plus its parameters.
 *
 * Pure readings of facts the caller already holds; no React, no clock.
 */
/** Asks arriving within this long of the first one in a cue share its banner. */
export const ARRIVAL_MERGE_MS = 3_000;
/** A non-urgent banner hides itself after this long; an urgent one stays. */
export const BANNER_AUTO_HIDE_MS = 8_000;
/** Silence on a foreground stream that is long enough to go and look. */
export const STALL_REFRESH_MS = 30_000;

/** The facts about one ask that the cue reads. */
export interface ArrivalAsk {
	ask_id: string;
	session_id?: string;
	session_name?: string;
	urgent?: boolean;
	status: string;
	/** The ask's first question; the banner's second line. */
	question?: string;
}

export type ArrivalTitleKey = "one" | "many_same" | "many_mixed";
export type ArrivalHaptic = "none" | "light" | "warning";

/** One banner. `merged` means "this REPLACES the banner already showing". */
export interface ArrivalCue {
	titleKey: ArrivalTitleKey;
	count: number;
	askIds: string[];
	sessionIds: string[];
	/** The one conversation's name, when `titleKey` carries `{name}`. */
	sessionName: string | null;
	/** The first new ask's first question (the banner's line 2). */
	question: string;
	urgent: boolean;
	/** Every new ask is in the conversation on screen. */
	sameConversation: boolean;
	haptic: ArrivalHaptic;
	/** Screen-reader priority for the announcement. */
	announce: "polite" | "assertive";
	/** `null`: stays until acted on (urgent). */
	autoHideMs: number | null;
	merged: boolean;
}

/** What carries between steps: the banner still inside its merge window. */
export interface ArrivalState {
	cue: ArrivalCue | null;
	/** `now` of the FIRST arrival in `cue`: the merge window runs from it. */
	since: number;
}

export const INITIAL_ARRIVAL_STATE: ArrivalState = { cue: null, since: 0 };

export interface ArrivalStep {
	/** The open-ask list last seen; `null` before the first read (no baseline). */
	prev: readonly ArrivalAsk[] | null;
	next: readonly ArrivalAsk[];
	foreground: boolean;
	typing: boolean;
	/** Epoch milliseconds, the CLIENT clock. */
	now: number;
	currentSessionId?: string | null;
}

const unique = (values: readonly string[]): string[] => [...new Set(values)];
const waiting = (row: ArrivalAsk): boolean => String(row.status || "open") === "open";

/**
 * Feed one observation of the open-ask list; get the cue it earns, if any.
 *
 * Keyed on NEW ASK IDS, not on the bare count rising: an ask answered in the same
 * read as another arrives still cues, and an ask already in `prev` never cues
 * twice. NOT IN FRONT: no cue, state untouched (the caller keeps advancing `prev`
 * so coming back does not replay a backlog). TYPING: the banner shows, with no
 * buzz. MERGING: a rise within `ARRIVAL_MERGE_MS` of the cue's first arrival
 * grows that cue, with no second buzz unless the merge made it urgent.
 */
export function stepArrival(
	state: ArrivalState,
	step: ArrivalStep,
): { state: ArrivalState; cue: ArrivalCue | null } {
	if (!step.foreground || step.prev === null) return { state, cue: null };
	const before = new Set(step.prev.filter(waiting).map((row) => row.ask_id));
	const arrived = step.next.filter((row) => waiting(row) && !before.has(row.ask_id));
	if (arrived.length === 0) return { state, cue: null };

	const open = state.cue;
	const merging = open !== null && step.now - state.since <= ARRIVAL_MERGE_MS;
	const askIds = unique([...(merging ? open.askIds : []), ...arrived.map((row) => row.ask_id)]);
	const sessionIds = unique([
		...(merging ? open.sessionIds : []),
		...arrived.map((row) => row.session_id ?? ""),
	]);
	const urgent = arrived.some((row) => row.urgent === true) || (merging && open.urgent === true);
	const names = unique(arrived.map((row) => row.session_name ?? "").filter((n) => n !== ""));
	const sessionName =
		sessionIds.length === 1 ? ((merging ? open.sessionName : null) ?? names[0] ?? null) : null;
	const titleKey: ArrivalTitleKey =
		askIds.length === 1 ? "one" : sessionIds.length === 1 ? "many_same" : "many_mixed";

	let haptic: ArrivalHaptic = urgent ? "warning" : "light";
	if (step.typing) haptic = "none";
	else if (merging && !(urgent && !open.urgent)) haptic = "none";

	const cue: ArrivalCue = {
		titleKey,
		count: askIds.length,
		askIds,
		sessionIds,
		sessionName,
		question: merging ? open.question : (arrived[0]?.question ?? ""),
		urgent,
		sameConversation:
			step.currentSessionId != null && sessionIds.every((id) => id === step.currentSessionId),
		haptic,
		announce: urgent ? "assertive" : "polite",
		autoHideMs: urgent ? null : BANNER_AUTO_HIDE_MS,
		merged: merging,
	};
	return { state: { cue, since: merging ? state.since : step.now }, cue };
}

/** The stream's connection as the connection state reads it. */
export type StreamConnection = "connected" | "reconnecting" | "disconnected";
export type StreamLiveness = "live" | "stale" | "refresh-now";

/**
 * Whether a foreground view of the asks can still be trusted.
 *
 *  - `refresh-now`: `STALL_REFRESH_MS` of silence — go and read the asks, counted
 *    from the later of the last frame and the last refresh attempt so a refresh
 *    that finds nothing is retried once per 30 s, not on every tick.
 *  - `stale`: the stream is not connected but the silence has not earned a read.
 *  - `live`: connected and recently heard from.
 *
 * A stalled stream is the failure with no signal — it reads `connected` while
 * nothing arrives — so the silence is judged whatever the connection says.
 */
export function streamLiveness(input: {
	now: number;
	lastFrameAt: number | null;
	connection: StreamConnection;
	lastRefreshAt?: number | null;
}): StreamLiveness {
	const heard = Math.max(input.lastFrameAt ?? 0, input.lastRefreshAt ?? 0);
	if (heard > 0 && input.now - heard >= STALL_REFRESH_MS) return "refresh-now";
	if (input.connection !== "connected") return "stale";
	return "live";
}
