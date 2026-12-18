/**
 * Mounts the ask watcher and the arrival banner above EVERY screen of the page
 * (ask revamp, PR 3a; the app's `ask-arrival-host.tsx`). The banner, the
 * announcement and the reads that feed them live here, not on a screen, so a
 * question raised while the reader is on the list, the inbox, the library or
 * another conversation announces itself the same way.
 *
 * WHAT DRIVES A READ of `GET /api/asks` (never a poll of its own):
 *   - the list stream's per-row `asks_open` MOVING (a question raised or settled);
 *   - the list stream (re)connecting;
 *   - the page coming back to the foreground;
 *   - `STALL_REFRESH_MS` of silence on the list stream (`streamLiveness`).
 * No cue on the first read of a connection (no baseline) or while hidden.
 *
 * NO BUZZ ON THIS PAGE, deliberately. The rules compute a haptic (the vectors pin
 * it) but the page has no settings screen that could carry the reader's off
 * switch, and a buzz that cannot be turned off is not the ruling ("a buzz you can
 * turn off, never a sound"). `navigator.vibrate` also does not exist on iOS and
 * needs a recent tap elsewhere. So none is wired; see the PR's open questions.
 */
import { useCallback, useEffect, useLayoutEffect, useRef } from "react";
import { askWatch, setWatchedConversation, useAskWatch } from "../ask-watch-live";
import { requestAskOpen } from "../lib/ask-open-request";
import {
	askSheetPresence,
	bannerStillOwed,
	noteAskArrivals,
	useAskSheetPresence,
} from "../lib/ask-sheet-presence";
import { listStreamHealth, retainSessionListStream, useSessions } from "../store";
import { navigate, navigateUp, useRoute } from "../router";
import { AskArrivalBanner, bannerAnnouncement } from "./ask-arrival-banner";

/** How often the stall check looks; the rule's own 30 s window decides. */
const STALL_CHECK_MS = 5_000;

export function AskArrivalHost() {
	const route = useRoute();
	const { sessions, connected } = useSessions();
	const { cue, cueSeq } = useAskWatch();
	/* The conversation ROOT only: on an agent sub-screen the banner's Answer must
	   take the reader back to the conversation, not stay put (the app's "back"). */
	const here = route.name === "session" && route.jobId === undefined ? route.sessionId : null;
	useLayoutEffect(() => setWatchedConversation(here), [here]);

	/* Not on the pairing screen: an unpaired page has no list to stream, and the
	   stream would only retry a refusal. */
	const paired = route.name !== "pair";
	useEffect(() => (paired ? retainSessionListStream() : undefined), [paired]);

	/* One signature of "which rows have how many open asks": a change is a
	   question raised or settled somewhere. Rows without asks drop out so unrelated
	   list frames do not read. */
	const signature = sessions
		.filter((row) => (row.asks_open ?? 0) > 0)
		.map((row) => `${row.session_id}:${row.asks_open}`)
		.join(",");
	useEffect(() => {
		if (connected && paired) void askWatch.refresh();
	}, [signature, connected, paired]);

	/* The page-level triggers below outlive a route change, so they read the pairing
	   screen through a ref: an unpaired page reads nothing and builds no cue. */
	const pairedRef = useRef(paired);
	pairedRef.current = paired;
	useEffect(() => {
		const wake = () => {
			if (pairedRef.current && document.visibilityState !== "hidden") void askWatch.refresh();
		};
		document.addEventListener("visibilitychange", wake);
		window.addEventListener("online", wake);
		const timer = setInterval(() => {
			if (!pairedRef.current || document.visibilityState === "hidden") return;
			const health = listStreamHealth();
			const verdict = askWatch.liveness({
				lastFrameAt: health.lastFrameAt,
				connection: health.connected ? "connected" : "disconnected",
			});
			if (verdict === "refresh-now") void askWatch.refresh();
		}, STALL_CHECK_MS);
		return () => {
			document.removeEventListener("visibilitychange", wake);
			window.removeEventListener("online", wake);
			clearInterval(timer);
		};
	}, []);

	/* A cue that lands while an asks sheet is open: the sheet covers this banner
	   (the page's banner is z-40, the Sheet z-50 with its siblings inert), so the
	   sheet draws its own "N new questions arrived" strip from what is reported
	   here (`lib/ask-sheet-presence.ts`). */
	const sheetOpen = useAskSheetPresence().openTokens.length > 0;
	useEffect(() => {
		if (cue === null) return;
		const known = askWatch.getSnapshot().asks ?? [];
		noteAskArrivals(
			cue.askIds.map((askId) => ({
				askId,
				sessionId: String(known.find((ask) => ask.ask_id === askId)?.session_id ?? ""),
			})),
		);
	}, [cue]);

	/* The sheet just closed over a banner the reader has already been shown inside
	   it (Show, or the sheet drawing that ask): drop it instead of repeating it. A
	   banner for anything the sheet did not show stays, with a fresh timer below. */
	const wasSheetOpen = useRef(false);
	useEffect(() => {
		const closed = wasSheetOpen.current && !sheetOpen;
		wasSheetOpen.current = sheetOpen;
		if (!closed) return;
		const shown = askWatch.getSnapshot().cue;
		if (shown !== null && !bannerStillOwed(shown.askIds, askSheetPresence.getState().acknowledged)) {
			askWatch.dismissCue();
		}
	}, [sheetOpen]);

	/* Auto-hide per the cue; a merged cue replaces the banner so the timer restarts
	   with it (`cueSeq`). An urgent cue has no timer. It does not run while a sheet
	   covers the banner: a timer that expires unseen is a banner silently lost, so
	   it starts afresh when the sheet closes. */
	useEffect(() => {
		if (cue === null || cue.autoHideMs === null || sheetOpen) return;
		void cueSeq;
		const timer = setTimeout(askWatch.dismissCue, cue.autoHideMs);
		return () => clearTimeout(timer);
	}, [cue, cueSeq, sheetOpen]);

	const answer = useCallback(() => {
		const shown = askWatch.getSnapshot().cue;
		if (shown === null) return;
		const sessionId = shown.sessionIds[0];
		const askId = shown.askIds[0];
		askWatch.dismissCue();
		if (!sessionId || askId === undefined) return;
		/* The request first: the conversation consumes it once it is in front. On
		   the conversation already open nothing navigates; elsewhere it is PUSHED, so
		   Back returns to where the reader was. */
		requestAskOpen(sessionId, askId);
		if (here === sessionId) return;
		const path = `/s/${encodeURIComponent(sessionId)}`;
		/* From an agent sub-screen of THIS conversation, go BACK to it (the app's
		   "back") rather than stacking a second copy of it over the sub-screen. */
		if (route.name === "session" && route.sessionId === sessionId) navigateUp(path);
		else navigate(path);
	}, [here, route]);

	/* The announcement lives in two regions that exist BEFORE they have text, which
	   is what makes a screen reader speak a change: urgent goes to the assertive
	   one, everything else to the polite one. */
	const text = cue === null ? "" : bannerAnnouncement(cue);
	return (
		<>
			<div aria-live="polite" aria-atomic="true" data-testid="ask-live-polite" className="sr-only">
				{cue !== null && cue.announce === "polite" ? text : ""}
			</div>
			<div aria-live="assertive" aria-atomic="true" data-testid="ask-live-assertive" className="sr-only">
				{cue !== null && cue.announce === "assertive" ? text : ""}
			</div>
			{cue !== null && paired ? (
				<AskArrivalBanner cue={cue} onAnswer={answer} onClose={askWatch.dismissCue} />
			) : null}
		</>
	);
}
