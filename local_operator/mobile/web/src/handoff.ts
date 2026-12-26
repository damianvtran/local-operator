import { capturePrivateScope } from "./private-storage";

/** Lost acks and temporary overload preserve the original key. Never turn a
 * typed refusal (e.g. create_capacity, start_target_unsaved) into a retry. */
export function retryableDelivery(error: unknown): boolean {
	if (!error || typeof error !== "object" || !("status" in error)) return false;
	const { status, code, body } = error as { status: number; code?: string; body?: Record<string, unknown> };
	return status === 408 || status === 502 || status === 504 || status === 429 ||
		(status === 503 && (!code || code === "busy" || code === "session_busy" || body?.retryable === true));
}

/** Give an upload a full minute, including its ack. A hung attempt is also
 * ambiguous: renew the signal only after it settles, never race two uploads.
 * Bound both elapsed time (suspended tabs) and request count (fast failures). */
export async function handoff<T>(
	post: (signal: AbortSignal) => Promise<T>,
	canReplay?: () => boolean,
): Promise<T> {
	const sameScope = capturePrivateScope();
	const end = Date.now() + 180_000;
	for (let attempt = 0; ; attempt++) {
		const controller = new AbortController();
		const timer = setTimeout(() => controller.abort(), Math.min(60_000, end - Date.now()));
		try {
			const receipt = await post(controller.signal);
			if (!sameScope()) throw new DOMException("Session changed", "AbortError");
			return receipt;
		} catch (error) {
			// Fetch rejects with TypeError; truncated JSON also loses the ack.
			const retry = retryableDelivery(error) || error instanceof TypeError || error instanceof SyntaxError ||
				(controller.signal.aborted && error instanceof Error && error.name === "AbortError");
			if (!canReplay || !retry || !sameScope(true) || attempt >= 11) throw error;
			const floor = error instanceof Error && "retryAfterMs" in error && typeof error.retryAfterMs === "number"
				? error.retryAfterMs : 0;
			const delay = Math.max(floor, Math.min(8_000, 500 * 2 ** attempt));
			if (Date.now() + delay >= end) throw error;
			await new Promise(resolve => setTimeout(resolve, delay));
			if (Date.now() >= end || !sameScope(true) || !canReplay()) throw error;
		} finally {
			clearTimeout(timer);
		}
	}
}
