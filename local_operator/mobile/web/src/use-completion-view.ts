import { useEffect, type RefObject } from "react";
import { markSessionSeen } from "./api";
import { confirmsRead } from "./lib/completion-receipt";
import type { SessionProjection } from "./types";

/** Poll cadence while the completion has not been acknowledged. */
const CHECK_MS = 500;
/** Consecutive refusals before the retry cadence starts backing off. */
const FAILURES_BEFORE_BACKOFF = 3;
/** Ceiling on the backed-off cadence: ~1 attempt/minute, not ~7,200/hour. */
const MAX_BACKOFF_MS = 60_000;

/** Mounting, subscribing and rendering offscreen history are not evidence of a
 * read. Sample the committed result while it is uncovered in the focused tab.
 * The effect captures identity and token together; navigation cancels its work.
 * A retained receipt can succeed while a newer, unobserved completion remains
 * unread. Verify the named target and the owner's actual watermark, not HTTP.
 */
export function useCompletionView(
	sessionId: string,
	projection: SessionProjection | null,
	root: RefObject<HTMLDivElement | null>,
	blocked: boolean,
) {
	const attention = projection?.attention;
	useEffect(() => {
		if (blocked || projection?.streaming || !attention?.unseen ||
			!attention.completion_token || !Array.isArray(attention.revision) ||
			attention.revision.length !== 2 || !attention.revision.every(Number.isSafeInteger) ||
			projection?.session_id !== sessionId ||
			attention.conversation_id !== `session/${sessionId}`) return;
		const reply = attention.human_unread;
		// Explicit null settles the human lane, even while newer background
		// activity is unseen. Only pre-lane projections omit this field.
		if (reply === null) return;
		const retained = Boolean(reply && reply.completion_token !== attention.completion_token);
		// A pass-through projection from an older owner may contain the earlier
		// answer but cannot target it. Never fall back to acknowledging later work.
		if (retained && attention.human_unread_supported !== true) return;
		const token = reply ? reply.completion_token : attention.completion_token;
		const anchor = reply ? reply.anchor_id : attention.anchor_id;
		if (!token || !anchor || (reply && (!Number.isSafeInteger(reply.sequence) ||
			reply.sequence <= attention.revision[1] || reply.sequence > attention.revision[0] ||
			retained !== (reply.sequence < attention.revision[0])))) return;
		let cancelled = false;
		let pending = false;
		let acknowledged = false;
		/** Consecutive refusals, and the earliest time the next attempt may run. */
		let refusals = 0;
		let nextAttempt = 0;
		// Count refusals AND unresolved 2xx together; version skew or alternating
		// outcomes must not buy a fresh budget for the same rendered token.
		const unresolved = (reason: unknown) => {
			refusals += 1;
			if (refusals === FAILURES_BEFORE_BACKOFF) console.warn(
				`[attention] could not mark ${sessionId} read after ${refusals} attempts; backing off`, reason,
			);
			if (refusals >= FAILURES_BEFORE_BACKOFF) nextAttempt = Date.now() +
				Math.min(MAX_BACKOFF_MS, CHECK_MS * 2 ** (refusals - FAILURES_BEFORE_BACKOFF + 1));
		};
		const check = () => {
			if (cancelled || pending || acknowledged ||
				document.visibilityState !== "visible" || !document.hasFocus() ||
				Date.now() < nextAttempt) return;
			const element = root.current?.querySelector<HTMLElement>(
				`[data-completion-anchor="${CSS.escape(anchor)}"][data-completion-complete="true"]`,
			);
			if (!element) return;
			const rect = element.getBoundingClientRect();
			// The end of a long result must be visible, not just its first line.
			const x = rect.left + rect.width / 2;
			const y = rect.bottom - 2;
			if (rect.height <= 0 || x < 0 || x >= innerWidth || y < 0 || y >= innerHeight) return;
			const top = document.elementFromPoint(x, y);
			if (!top || !element.contains(top)) return;
			pending = true;
			void (retained ? markSessionSeen(sessionId, token, "human_unread") : markSessionSeen(sessionId, token))
				.then((answer) => {
					if (answer?.ok && confirmsRead(sessionId, attention, reply, answer.attention)) acknowledged = true;
					else unresolved("answer did not settle the rendered completion");
				})
				.catch((error: unknown) => unresolved(error))
				.finally(() => { pending = false; });
		};
		const timer = window.setInterval(check, CHECK_MS);
		const frame = requestAnimationFrame(check);
		return () => {
			cancelled = true;
			clearInterval(timer);
			cancelAnimationFrame(frame);
		};
	}, [sessionId, projection?.session_id, projection?.streaming, attention?.completion_token,
		attention?.anchor_id, attention?.unseen, attention?.conversation_id, attention?.human_unread_supported,
		attention?.human_unread?.completion_token, attention?.human_unread?.anchor_id,
		attention?.human_unread?.sequence, attention?.human_unread === null, attention?.revision?.[0], attention?.revision?.[1], blocked, root]);
}
