/**
 * Whether an asks sheet is open, and what arrived under it (ask revamp PR 3b; the
 * app's `ask-sheet-presence.ts`).
 *
 * WHY THIS EXISTS. The arrival banner is drawn by a host above every screen at
 * z-40, and the sheet is a modal at z-50 that makes its siblings inert: it covers
 * the banner. A question raised while the sheet was open used to land on a banner
 * nobody could see, whose 8 s timer ran out unseen. This store is the small
 * meeting point between the two sides: the host reports each cue's asks here
 * while a sheet is open (the sheet draws its own "N new questions arrived" strip
 * from them) and holds its auto-hide while one is.
 *
 * It imports no component, so the sheet can read it without a cycle. Module
 * scope, like the watcher: one sheet is in front at a time.
 */
import { useSyncExternalStore } from "react";

export interface AskSheetPresence {
	/** Tokens of the sheets that are open now. */
	openTokens: readonly string[];
	/** Ask ids raised while a sheet was open, in arrival order. Kept after the
	 *  last sheet closes (the host reads it then) and cleared when the next opens. */
	arrived: readonly string[];
	/** The conversation each arrived ask belongs to (`""` when unknown). A
	 *  conversation's own sheet draws only its own arrivals; the others' banners
	 *  stay held until it closes. */
	sessionOf: Readonly<Record<string, string>>;
	/** Of those, the ones the reader has been taken to (the strip's Show, or the
	 *  sheet showing the ask), so a banner for them is not owed after close. */
	acknowledged: readonly string[];
}

const initial = (): AskSheetPresence => ({ openTokens: [], arrived: [], sessionOf: {}, acknowledged: [] });

let state = initial();
const listeners = new Set<() => void>();
const set = (next: AskSheetPresence) => {
	state = next;
	for (const listener of [...listeners]) listener();
};

export const askSheetPresence = {
	getState: (): AskSheetPresence => state,
	subscribe: (listener: () => void): (() => void) => {
		listeners.add(listener);
		return () => listeners.delete(listener);
	},
};

export function useAskSheetPresence(): AskSheetPresence {
	return useSyncExternalStore(askSheetPresence.subscribe, askSheetPresence.getState);
}

const unique = (ids: readonly string[]): string[] => [...new Set(ids)];

/** A sheet opened; returns the call that says it closed. */
export function registerOpenAskSheet(token: string): () => void {
	set({
		...state,
		openTokens: state.openTokens.includes(token) ? state.openTokens : [...state.openTokens, token],
		...(state.openTokens.length === 0 ? { arrived: [], sessionOf: {}, acknowledged: [] } : {}),
	});
	return () => set({ ...state, openTokens: state.openTokens.filter((held) => held !== token) });
}

export const isAskSheetOpen = (): boolean => state.openTokens.length > 0;

/** The host's report of a cue's asks. Ignored while no sheet is open (the banner
 *  is then the surface). */
export function noteAskArrivals(arrivals: readonly { askId: string; sessionId: string }[]): void {
	if (!isAskSheetOpen() || arrivals.length === 0) return;
	const sessionOf = { ...state.sessionOf };
	for (const { askId, sessionId } of arrivals) sessionOf[askId] = sessionId;
	set({ ...state, arrived: unique([...state.arrived, ...arrivals.map((arrival) => arrival.askId)]), sessionOf });
}

/** The reader has been shown these asks. */
export function acknowledgeAskArrivals(askIds: readonly string[]): void {
	if (askIds.length === 0) return;
	set({ ...state, acknowledged: unique([...state.acknowledged, ...askIds]) });
}

/** Whether a banner held across a sheet's lifetime is still owed: every ask it
 *  names was already shown inside the sheet, so a banner after close would only
 *  repeat it. */
export function bannerStillOwed(cueAskIds: readonly string[], acknowledged: readonly string[]): boolean {
	const seen = new Set(acknowledged);
	return cueAskIds.some((id) => !seen.has(id));
}

export const resetAskSheetPresence = (): void => set(initial());
