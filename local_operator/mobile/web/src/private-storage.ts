import { clearHeldContinuations } from "./continuation-memory";
import { clearPendingEchoes } from "./pending-echo";

/* The login page also sweeps these prefixes, including in ANOTHER tab.
   A generation, not a credential: delayed uploads must not pick up a
   replacement cookie or put old drafts back after that sweep. */
const SCOPE_KEY = "lo-mobile-draft:scope:";
let generation = 0;
export function capturePrivateScope(): (requireMarker?: boolean) => boolean {
	const current = generation;
	try {
		let scope = localStorage.getItem(SCOPE_KEY);
		if (!scope) {
			scope = `${Date.now()}:${Math.random()}`;
			localStorage.setItem(SCOPE_KEY, scope);
		}
		return () => {
			try { return current === generation && localStorage.getItem(SCOPE_KEY) === scope; }
			catch { return false; }
		};
	} catch {
		// An explicit send can finish in memory, but another tab's login
		// sweep is unverifiable. Never authorize a follow-up write on it.
		return (requireMarker = false) => !requireMarker && current === generation;
	}
}

const PRIVATE_STORAGE_PREFIXES = ["lo-mobile-command:", "lo-mobile-draft:"];

/** Remove content-bearing state when authentication changes ownership.
 * Theme and other non-private preferences deliberately survive sign-out. */
export function clearPrivateSessionStorage(): void {
	generation++;
	for (let index = localStorage.length - 1; index >= 0; index--) {
		const key = localStorage.key(index);
		if (key && PRIVATE_STORAGE_PREFIXES.some((prefix) => key.startsWith(prefix))) {
			localStorage.removeItem(key);
		}
	}
	/* The pending echoes are content-bearing state too — they hold what the user
	   typed — and they live in MEMORY, so the prefix sweep above cannot reach
	   them. Both callers currently follow this with a page load (the 401 handler
	   and the login page's own inline sweep), which is what actually discards
	   module state today; dropping them here is what makes this function's
	   promise — one purge point for private content — true on its own rather
	   than one reload away from being true. The login page's own script cannot
	   do this half: it runs in a page that never loaded this bundle. */
	clearPendingEchoes();
	/* Retry envelopes localStorage could not hold live in memory for the same
	   reason: they carry the user's words and images. */
	clearHeldContinuations();
}
