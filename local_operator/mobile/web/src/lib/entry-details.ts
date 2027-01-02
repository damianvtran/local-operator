/**
 * On-demand tool details for rows the compact seed stripped (`?details=lazy`).
 *
 * The relay's seed frame posts `tail=20&details=lazy` on the conversation
 * switch (`store.ts`), which sheds every settled tool row's expand payload
 * (`output`, `diff`, `partial`, bulky `args`) so the first frame carries the
 * rows a phone viewport paints and little else. The full payload is one
 * `GET /api/sessions/{id}/entries/{id}/details` away, and this module is the
 * one place this client asks for it: fetched the first time a row is expanded,
 * kept for the tab's lifetime (a settled tool call's details never change), and
 * de-duplicated so a double-tap or a re-expand while in flight asks once.
 *
 * Nothing here rejects: a failed read resolves `null` and the row offers a
 * retry, so a dropped read can never unmount the transcript or blank the rows
 * around it.
 */
import { getEntryDetails } from "../api";
import type { TranscriptEntry, TranscriptEntryDetails } from "../types";

/** Bounded like the projection LRU: a long tab that expands rows across many
 *  conversations keeps the newest handful of payloads, not an unbounded map of
 *  every tool output it ever read. */
const MAX_CACHED_ENTRIES = 256;

const cached = new Map<string, TranscriptEntryDetails>();
const inFlight = new Map<string, Promise<TranscriptEntryDetails | null>>();

/** The cache identity of one tool row: the call id when the row carries one.
 *  The row's own id is not stable across folds (a live row is `tc-<call>`, a
 *  durable one `<msg>:<call>`) while the call id is what both folds agree on —
 *  and the route itself matches either. */
export function entryDetailsKey(
	sessionId: string,
	entry: Pick<TranscriptEntry, "id" | "tool_call_id">,
): string {
	return `${sessionId}\u0000${entry.tool_call_id || entry.id}`;
}

/** The payload already held for this row, or `null` before it is fetched. */
export function cachedEntryDetails(key: string): TranscriptEntryDetails | null {
	return cached.get(key) ?? null;
}

function remember(key: string, details: TranscriptEntryDetails): void {
	if (cached.has(key)) return;
	for (const oldest of cached.keys()) {
		if (cached.size < MAX_CACHED_ENTRIES) break;
		cached.delete(oldest);
	}
	cached.set(key, details);
}

/** The route's `{entry_id, details}` body, or `null` for anything that is not
 *  a details object (a 404 body, a malformed answer, a proxy's HTML page). */
function detailsOf(payload: unknown): TranscriptEntryDetails | null {
	if (payload === null || typeof payload !== "object") return null;
	const details = (payload as { details?: unknown }).details;
	return details !== null && typeof details === "object" && !Array.isArray(details)
		? (details as TranscriptEntryDetails)
		: null;
}

/** The row's full details, fetched once per tool call. Resolves the payload, or
 *  `null` when the read failed (the caller offers a retry); never rejects. */
export function loadEntryDetails(
	sessionId: string,
	entry: Pick<TranscriptEntry, "id" | "tool_call_id">,
): Promise<TranscriptEntryDetails | null> {
	const key = entryDetailsKey(sessionId, entry);
	const hit = cached.get(key);
	if (hit) return Promise.resolve(hit);
	const pending = inFlight.get(key);
	if (pending) return pending;
	const ask = getEntryDetails(sessionId, entry.id)
		.then((payload) => {
			const details = detailsOf(payload);
			if (details) remember(key, details);
			return details;
		})
		.catch(() => null);
	inFlight.set(key, ask);
	void ask.finally(() => {
		if (inFlight.get(key) === ask) inFlight.delete(key);
	});
	return ask;
}

/** The row with its fetched details merged over the stripped copy. The answer
 *  is the row's original payload and so authoritative; the seed's copy only
 *  fills a field the answer does not carry (never erased — the expansion's
 *  `intent`/`error` fields live outside `details` and are always whole). */
export function withFetchedDetails(
	entry: TranscriptEntry,
	details: TranscriptEntryDetails,
): TranscriptEntry {
	return { ...entry, details: { ...entry.details, ...details } };
}

/** Forgets every cached payload. For tests, and so a sign-out cannot leave one
 *  account's tool output readable to the next (the cache is per-tab). */
export function clearEntryDetailsCache(): void {
	cached.clear();
	inFlight.clear();
}
