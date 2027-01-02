/**
 * Hash-based routing, hand-rolled. Routes: `#/`, `#/past`, `#/pair`,
 * `#/s/:sessionId`, `#/s/:sessionId/a/:jobId`. A hash router is the right
 * shape here because the daemon
 * serves a single static bundle and no server-side route table exists.
 *
 * `#/new` USED TO BE A ROUTE and is not one any more: starting a session is a
 * single tap on the list's own footer, which then lands on `#/s/<id>`. The old
 * hash is deliberately NOT an error — a bookmark, an old notification or a
 * stale in-app link must land somewhere sensible — so `/new` parses as the
 * list, exactly like an unknown path.
 */
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { clearSessionOpenClick, noteSessionOpenClick } from "./open-receipt";

/** Delivery belongs to the original session; focus/navigation belongs only
 * to the screen that requested it. Hash changes precede React's unmount. */
export function useRouteGuard() {
	const mounted = useRef(true);
	useLayoutEffect(() => {
		mounted.current = true;
		return () => { mounted.current = false; };
	}, []);
	const hash = location.hash;
	return () => mounted.current && location.hash === hash;
}

export type Route =
	| { name: "list" }
	| { name: "past" }
	| { name: "account-routing" }
	| { name: "pair" }
	| { name: "library" }
	| { name: "library-asset"; assetId: string }
	| { name: "notifications" }
	| { name: "notification"; itemId: string }
	| { name: "session"; sessionId: string; jobId?: string };

export function parseHash(hash: string): Route {
	const path = hash.replace(/^#/, "") || "/";
	if (path === "/past") return { name: "past" };
	if (path === "/settings/account-routing") return { name: "account-routing" };
	/* Device pairing (stage D). A TOP-LEVEL route rather than a sheet, because the
	   flow generates a key, claims a code and then waits for a human on ANOTHER
	   device — a state that has to survive whatever the reader does in the meantime. */
	if (path === "/pair") return { name: "pair" };
	/* The Library (design §6.3): a list and a deep-linkable asset. The asset
	   route is matched first for the same reason the subagent route is: the
	   list's own pattern would otherwise swallow its prefix. */
	if (path === "/library") return { name: "library" };
	const libraryAsset = path.match(/^\/library\/a\/([^/]+)$/);
	if (libraryAsset) {
		return { name: "library-asset", assetId: decodeURIComponent(libraryAsset[1]) };
	}
	/* The inbox (notifications design §9): the reel and one item. Ids carry a
	   `:` for asks (`ask:<session>:<ask>`), so the segment is percent-decoded. */
	if (path === "/notifications") return { name: "notifications" };
	const notification = path.match(/^\/notifications\/([^/]+)$/);
	if (notification) return { name: "notification", itemId: decodeURIComponent(notification[1]) };
	const agent = path.match(/^\/s\/([^/]+)\/a\/([^/]+)$/);
	if (agent) {
		return {
			name: "session",
			sessionId: decodeURIComponent(agent[1]),
			jobId: decodeURIComponent(agent[2]),
		};
	}
	const session = path.match(/^\/s\/([^/]+)$/);
	if (session) return { name: "session", sessionId: decodeURIComponent(session[1]) };
	return { name: "list" };
}

const ROUTE_STATE_KEY = "loMobileHasInAppPredecessor";
const RECEIPT_READER_KEY = "loMobileReceiptReader";

export function isReceiptReaderEntry(itemId: string): boolean {
	const route = parseHash(location.hash);
	return route.name === "notification" && route.itemId === itemId && history.state?.[RECEIPT_READER_KEY] === itemId;
}

/** Like the Questions sheet, claim one same-location Back step, not a route.
    A dormant entry after Forward or reload is not an instruction to fetch. */
export function claimReceiptReaderEntry(itemId: string): void {
	const route = parseHash(location.hash);
	if (route.name === "notification" && route.itemId === itemId && !isReceiptReaderEntry(itemId)) {
		history.pushState({ ...history.state, [RECEIPT_READER_KEY]: itemId }, "");
	}
}

export function navigate(
	to: string,
	options: { replace?: boolean; hasInAppPredecessor?: boolean } = {},
): void {
	/* Relay-web open receipt: an in-app navigation to a session is the user
	   gesture that opens it (click/tap/keyboard activation all run this
	   synchronously). Stamp the gesture time so the session screen's stream
	   effect can report click -> routed without guessing; any other route
	   clears it so a stale gesture never labels a later open. */
	if (parseHash(`#${to}`).name === "session") noteSessionOpenClick();
	else clearSessionOpenClick();
	const method = options.replace ? "replaceState" : "pushState";
	/* A pushed route has a chronological in-app predecessor. A replacement must
	   opt into that claim: hierarchy fallback replaces an untrusted external
	   predecessor and therefore must remain false at every recursive level. */
	const hasInAppPredecessor = options.hasInAppPredecessor ?? !options.replace;
	const state = { ...history.state, [ROUTE_STATE_KEY]: hasInAppPredecessor };
	delete state[RECEIPT_READER_KEY];  // Route changes never copy a notice's modal entry.
	history[method](state, "", `#${to}`);
	window.dispatchEvent(new PopStateEvent("popstate", { state: history.state }));
}

export function navigateUp(fallback: string): void {
	if (history.state?.[ROUTE_STATE_KEY]) {
		/* A browser Back gesture lands on an unknown predecessor; do not let an
		   older click stamp label it (the opened screen uses its routed time). */
		clearSessionOpenClick();
		history.back();
		return;
	}
	/* A direct route has no trustworthy in-app predecessor. Replacing it with a
	   hierarchy parent preserves that fact so repeated Back keeps climbing to
	   root instead of eventually escaping Local Operator. */
	navigate(fallback, { replace: true, hasInAppPredecessor: false });
}

/**
 * Rewrite a hash that RESOLVED to the list but does not SPELL the list.
 *
 * ``#/new`` used to be a route and is one no longer, so ``parseHash`` sends it —
 * and every other unrecognised path — to the list. Rendering the list while the
 * address bar still reads ``#/new`` leaves a bookmark or a shared link naming a
 * screen that does not exist, and the history entry misreporting where the
 * reader is (UX round 1, U5). The list IS the right answer for those paths, so
 * the URL is corrected to say so.
 *
 * A REPLACEMENT, never a push: canonicalising is not a navigation, and a reader
 * pressing Back must not land on the stale spelling again. ``parseHash`` stays
 * PURE — this belongs to the route effect, which is the only place that knows
 * the current URL is also the current state.
 */
function canonicaliseListHash(): void {
	if (parseHash(location.hash).name !== "list") return;
	if (location.hash === "" || location.hash === "#/") return;
	history.replaceState({ ...history.state, [ROUTE_STATE_KEY]: false }, "", "#/");
}

export function useRoute(): Route {
	const [route, setRoute] = useState<Route>(() => parseHash(location.hash));
	useEffect(() => {
		/* The MOUNT pass canonicalises too: a deep link straight to `#/new` is
		   the case a reader is most likely to arrive by. No `setRoute` here — the
		   hash this call rewrites parses to the same route already in state, and
		   the rewrite fires no event of its own. */
		canonicaliseListHash();
		const onChange = () => {
			canonicaliseListHash();
			setRoute(parseHash(location.hash));
		};
		window.addEventListener("hashchange", onChange);
		window.addEventListener("popstate", onChange);
		return () => {
			window.removeEventListener("hashchange", onChange);
			window.removeEventListener("popstate", onChange);
		};
	}, []);
	return route;
}
