import { useCallback, useEffect, useRef } from "react";
import { canPrefetchProjection, prefetchProjection } from "../store";
import type { SessionSummary } from "../types";

/** How many of the top visible rows the idle pass warms. Hover intent can
 *  still warm the row the reader is actually reaching for. */
export const LIST_PREFETCH_ROWS = 3;
/** Let the list paint and settle before spending bandwidth on conversations
 *  nobody has asked for yet. */
export const LIST_PREFETCH_IDLE_MS = 400;

/** Warm the first visible conversations with the same SSE seed the
 *  conversation screen opens, so a tap paints from the cached projection and
 *  the real open's `have=` returns a tiny `unchanged`. Bounded to
 *  `LIST_PREFETCH_ROWS` idle rows plus the hovered row; aborted on hide,
 *  offline and navigation (unmount). No receipt: only the real open opts in. */
export function useListPrefetch(rows: SessionSummary[]): (sessionId: string) => void {
	const attempted = useRef(new Set<string>());
	const inflight = useRef(new Map<string, AbortController>());
	const warm = useCallback((sessionId: string) => {
		if (attempted.current.has(sessionId)) return;
		if (!canPrefetchProjection(sessionId)) return;
		attempted.current.add(sessionId);
		const controller = new AbortController();
		inflight.current.set(sessionId, controller);
		void prefetchProjection(sessionId, controller.signal).finally(() => {
			if (inflight.current.get(sessionId) === controller) inflight.current.delete(sessionId);
			/* An aborted warm (hide, navigation) may run again; a failed one
			   is retried by hover intent alone, never by the idle pass. */
			if (controller.signal.aborted) attempted.current.delete(sessionId);
		});
	}, []);
	const ids = rows.slice(0, LIST_PREFETCH_ROWS).map(row => row.session_id).join("\n");
	useEffect(() => {
		const abortAll = () => {
			for (const controller of inflight.current.values()) controller.abort();
			inflight.current.clear();
		};
		let timer: ReturnType<typeof setTimeout> | undefined;
		const current = ids ? ids.split("\n") : [];
		const schedule = () => {
			if (timer !== undefined || current.length === 0) return;
			if (document.hidden || navigator.onLine === false) return;
			timer = setTimeout(() => {
				timer = undefined;
				if (document.hidden || navigator.onLine === false) return;
				for (const id of current) warm(id);
			}, LIST_PREFETCH_IDLE_MS);
		};
		const onVisibility = () => {
			if (document.hidden) {
				if (timer !== undefined) {
					clearTimeout(timer);
					timer = undefined;
				}
				abortAll();
			} else schedule();
		};
		schedule();
		document.addEventListener("visibilitychange", onVisibility);
		return () => {
			document.removeEventListener("visibilitychange", onVisibility);
			if (timer !== undefined) clearTimeout(timer);
			abortAll();
		};
	}, [ids, warm]);
	return warm;
}
