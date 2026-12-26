import { useRef } from "react";
import { HttpError, startSession } from "../api";
import { retryableDelivery } from "../handoff";
import { capturePrivateScope } from "../private-storage";
import { messageRuntime, useCapabilities } from "../store";

/** Each Start control has one intent for the lifetime of its route. A tap
 * after the deadline must not mint another session for an unknown outcome.
 * Keep the original capability as well: reconnect must not downgrade a retry. */
export function useSessionStart(temporary = false) {
	const capability = useCapabilities()?.session_start;
	const retry = useRef<{ sameScope: () => boolean; send: () => ReturnType<typeof startSession> } | null>(null);
	return async () => {
		const input = temporary ? { temporary: true } : {};
		if (!retry.current) {
			if (capability?.version !== 1 || capability.durable_idempotency !== true) return startSession(input);
			const id = crypto.randomUUID();
			retry.current = { sameScope: capturePrivateScope(), send: () => startSession(input, capability, id) };
		}
		if (!retry.current.sameScope()) throw new DOMException("Session changed", "AbortError");
		try {
			const result = await retry.current.send();
			retry.current = null;
			return result;
		} catch (error) {
			if (error instanceof HttpError && !retryableDelivery(error)) {
				retry.current = null;
				throw error;
			}
			throw new Error(messageRuntime.t("relay.pairing.error.network"));
		}
	};
}
