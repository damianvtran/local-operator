/**
 * A one-shot, expiring request to "open this conversation's sheet on this ask".
 *
 * WHY A REQUEST AND NOT A POLICY. The sheet never opens by itself (operator
 * ruling 2026-12-17: "show a banner and a count"). The one thing that may open it
 * is a deliberate press — the arrival banner's Answer — and that press happens on
 * one screen while the sheet lives on another, so it leaves a note the
 * conversation screen consumes when it is in front. Expiring, because a request
 * the target never consumed (a route that failed to open) must not open a sheet
 * minutes later over something the reader is doing.
 */
export const ASK_OPEN_REQUEST_TTL_MS = 15_000;

interface Request {
	sessionId: string;
	askId: string;
	at: number;
}

let pending: Request | null = null;
const listeners = new Set<() => void>();

/** Called when a request is made, so a conversation that is ALREADY in front (no
 *  mount to consume it on) can take it. Returns the unsubscribe. */
export function onAskOpenRequest(listener: () => void): () => void {
	listeners.add(listener);
	return () => listeners.delete(listener);
}

export function requestAskOpen(sessionId: string, askId: string, now = Date.now()): void {
	pending = { sessionId, askId, at: now };
	for (const listener of [...listeners]) listener();
}

/** Take the request for THIS conversation, or `null`. A request for another
 *  conversation is left alone; an expired one is dropped. */
export function consumeAskOpen(sessionId: string, now = Date.now()): string | null {
	if (pending === null) return null;
	if (now - pending.at > ASK_OPEN_REQUEST_TTL_MS) {
		pending = null;
		return null;
	}
	if (pending.sessionId !== sessionId) return null;
	const { askId } = pending;
	pending = null;
	return askId;
}

export function clearAskOpenRequest(): void {
	pending = null;
}
