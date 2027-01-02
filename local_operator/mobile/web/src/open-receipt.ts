/**
 * Relay-web open receipts: the browser's half of the <300 ms conversation
 * switch measurement.
 *
 * The desktop renderer reports click -> routed -> parsed -> painted as one
 * `op:"receipt"` row in `desktop-interactions.log`; relay-web had no receipt
 * door, so switch timing on this surface was unmeasurable. This module stamps
 * the same four client-clock moments and posts them, fire-and-forget, once per
 * open to `POST /api/interactions/receipt` (which fixes `surface: "relay-web"`
 * server-side and queues the row on the same off-loop bounded writer).
 *
 * Discipline: the post NEVER blocks or affects paint (scheduled after the
 * painted frame, `void` promise, errors swallowed, no retry), and it is gated
 * on `capabilities.interaction_receipt` so an older relay that has no route is
 * never probed with a 404. The payload is metadata only: two ids and four
 * epoch-ms numbers, the same closed shape the daemon's `RelayOpenReceipt`
 * model validates.
 */

/** The daemon capability key this client gates the post on. */
export type ReceiptCapabilities =
	| {
			interaction_receipt?: {
				available?: boolean;
				version?: number;
				surfaces?: string[];
			};
	  }
	| null
	| undefined;

/** True only when the relay advertised the receipt route. An older relay
 *  omits the key entirely; a body sent to it would 404 (and be ignored), so
 *  the gate keeps the wire clean. */
export function receiptEnabled(capabilities: ReceiptCapabilities): boolean {
	return capabilities?.interaction_receipt?.available === true;
}

/** The four stamps of ONE conversation open, epoch ms from the client clock. */
export interface OpenReceiptStamps {
	streamId: string;
	sessionId: string;
	clickMs: number;
	routedMs: number;
	parsedMs: number;
	paintedMs: number;
}

/* A user gesture (tap/click/keyboard activation) that navigates to a session
   stamps its time here. The session screen's stream-open effect consumes it
   on the next turn, so `click` is the gesture's own time, not the later
   effect's. Bounded: an unconsumed stamp older than CLICK_WINDOW_MS is not a
   click that opened anything (and any other navigation clears it), so a stale
   stamp can never be attributed to an unrelated later open. */
const CLICK_WINDOW_MS = 5000;
let pendingClickAt: number | null = null;

export function noteSessionOpenClick(at = Date.now()): void {
	pendingClickAt = at;
}

export function clearSessionOpenClick(): void {
	pendingClickAt = null;
}

/** Consume the pending gesture stamp once, if it is fresh enough to describe
 *  this open. Returns null when no real click preceded the route (deep link,
 *  reload, notification): the caller then uses its own routed time as click. */
export function takeSessionOpenClick(now = Date.now()): number | null {
	const at = pendingClickAt;
	pendingClickAt = null;
	return at !== null && now >= at && now - at <= CLICK_WINDOW_MS ? at : null;
}

/** 16 random bytes as 32 lowercase hex: the daemon's `stream_id` join key. */
export function newStreamId(): string {
	const bytes = new Uint8Array(16);
	if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
		crypto.getRandomValues(bytes);
	} else {
		for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
	}
	let out = "";
	for (const byte of bytes) out += byte.toString(16).padStart(2, "0");
	return out;
}

/** Run `callback` after the browser has painted the frame that follows this
 *  call: two animation frames later (the first callback runs before a paint,
 *  the second after it). Falls back to a macrotask where rAF is unavailable
 *  (non-browser test environments). */
export function afterPaint(callback: () => void): void {
	if (typeof requestAnimationFrame === "function") {
		requestAnimationFrame(() => {
			requestAnimationFrame(() => callback());
		});
		return;
	}
	setTimeout(callback, 0);
}

/** POST one receipt, fire-and-forget: never retried, never awaited, every
 *  failure swallowed so diagnostics can never affect paint or navigation. */
export function postOpenReceipt(stamps: OpenReceiptStamps): void {
	try {
		void fetch("/api/interactions/receipt", {
			method: "POST",
			credentials: "same-origin",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({
				stream_id: stamps.streamId,
				session_id: stamps.sessionId,
				click_ms: stamps.clickMs,
				routed_ms: stamps.routedMs,
				parsed_ms: stamps.parsedMs,
				painted_ms: stamps.paintedMs,
			}),
			/* Let the post outlive a fast follow-up navigation (it fires after
			   paint, when the reader may already be switching again). */
			keepalive: true,
		})?.catch(() => {});
	} catch {
		/* Synchronous fetch failure: diagnostics never affect paint. */
	}
}
