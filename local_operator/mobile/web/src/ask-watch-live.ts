/**
 * The page's one ask watcher, wired to the real clock, the real read and the
 * real document. Module state, like the store it reads; the host
 * (`components/ask-arrival-host.tsx`) feeds it triggers and draws its cue, and the
 * conversation screen reaches it to refresh when a stale dock is pressed.
 */
import { useSyncExternalStore } from "react";
import { getAsks } from "./api";
import { createAskWatch } from "./ask-watch";
import { sessionNameOf } from "./store";

const TEXT_ENTRY_SELECTOR =
	'textarea, input:not([type="checkbox"]):not([type="radio"]):not([type="button"]):not([type="submit"]):not([type="reset"]), [contenteditable=""], [contenteditable="true"]';

const watched: { sessionId: string | null } = { sessionId: null };

export const askWatch = createAskWatch({
	read: async () => (await getAsks()).asks,
	now: () => Date.now(),
	currentSessionId: () => watched.sessionId,
	sessionName: sessionNameOf,
	foreground: () => typeof document === "undefined" || document.visibilityState !== "hidden",
	typing: () => {
		const active = document.activeElement;
		return active instanceof HTMLElement && active.matches(TEXT_ENTRY_SELECTOR);
	},
});


/** The conversation ROOT on screen (the host's route reading), for the cue's
 *  "same conversation" rule. */
export function setWatchedConversation(sessionId: string | null): void {
	watched.sessionId = sessionId;
}

export function useAskWatch() {
	return useSyncExternalStore(askWatch.subscribe, askWatch.getSnapshot);
}
