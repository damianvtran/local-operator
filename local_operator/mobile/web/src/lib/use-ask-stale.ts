import { useEffect, useState } from "react";

/**
 * When the ask dock may say "may be out of date". The mark is a claim that the
 * dock's data is old, so it needs a real not-live state, not the moment before
 * the first live frame: `connected` is also false on every cold mount and while
 * the first snapshot is awaited, and those end within a second or two on a
 * healthy relay. Only a conversation still not live after this grace is stale; it
 * clears the instant it is live again. (The app's `useAskBarStale`, same 6 s.)
 */
export const ASK_STALE_GRACE_MS = 6_000;

export function useAskStale(notLive: boolean, graceMs: number = ASK_STALE_GRACE_MS): boolean {
	const [stale, setStale] = useState(false);
	useEffect(() => {
		if (!notLive) {
			setStale(false);
			return;
		}
		const timer = setTimeout(() => setStale(true), graceMs);
		return () => clearTimeout(timer);
	}, [notLive, graceMs]);
	return stale;
}
