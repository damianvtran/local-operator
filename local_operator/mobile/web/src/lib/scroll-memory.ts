/**
 * Five-minute memory for a conversation's scroll position.
 *
 * Returning to a conversation within a few minutes puts the reader back on the
 * row they were reading; after five minutes the conversation may have moved on
 * materially, so the reader belongs at the latest progress instead. The clock
 * is keyed on when the position was MEASURED (the timestamp written alongside
 * the offset), never on when it was last read — opening a conversation must
 * not extend its own freshness.
 *
 * The legacy plain numeric string stays at `lo-mobile-scroll:<scrollKey>` and
 * the measurement epoch-ms rides in a sibling `lo-mobile-scroll-at:<scrollKey>`
 * key, so an offset without a valid timestamp (a pre-TTL legacy entry) falls
 * back to the bottom instead of living forever. Both raw strings must be
 * non-null and non-blank before `Number(...)`: `Number(null)` and `Number("")`
 * are both `0`. A `savedAt` slightly in the future (clock skew) has a negative
 * age, which is `< TTL` and is treated as fresh until `now - savedAt` reaches
 * the TTL. Storage failures are swallowed: losing scroll memory is a lost
 * convenience, never a broken transcript.
 */
export const CONVERSATION_SCROLL_TTL_MS = 5 * 60 * 1000;

const offsetKey = (scrollKey: string) => `lo-mobile-scroll:${scrollKey}`;
const savedAtKey = (scrollKey: string) => `lo-mobile-scroll-at:${scrollKey}`;

export function readSavedScrollOffset(
	storage: Pick<Storage, "getItem">,
	scrollKey: string,
	now: number = Date.now(),
): number | null {
	try {
		const rawOffset = storage.getItem(offsetKey(scrollKey));
		const rawSavedAt = storage.getItem(savedAtKey(scrollKey));
		if (rawOffset === null || rawOffset.trim() === "") return null;
		if (rawSavedAt === null || rawSavedAt.trim() === "") return null;
		const scrollTop = Number(rawOffset);
		const savedAt = Number(rawSavedAt);
		if (!Number.isFinite(scrollTop) || scrollTop <= 0) return null;
		if (!Number.isFinite(savedAt)) return null;
		return now - savedAt < CONVERSATION_SCROLL_TTL_MS ? scrollTop : null;
	} catch {
		return null;
	}
}

export function writeSavedScrollOffset(
	storage: Pick<Storage, "setItem">,
	scrollKey: string,
	scrollTop: number,
	now: number = Date.now(),
): void {
	try {
		storage.setItem(offsetKey(scrollKey), String(scrollTop));
		storage.setItem(savedAtKey(scrollKey), String(now));
	} catch {
		/* Storage unavailable: lose convenience, never throw. */
	}
}
