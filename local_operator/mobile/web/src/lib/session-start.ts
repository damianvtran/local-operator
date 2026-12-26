import { useReducer } from "react";
import { SESSION_ID_RE } from "./session-mentions";
import { navigate } from "../router";
import { HttpError, startSession } from "../api";
import { retryableDelivery } from "../handoff";
import { capturePrivateScope } from "../private-storage";
import { messageRuntime, useCapabilities } from "../store";

/** Retain the key and original capability across remounts, not just renders.
 * A typed hold identifies an existing birth, not a successful launch. Only
 * an explicit Open can follow it; never dispatch a prompt on that basis. */
interface Attempt {
	sameScope: ReturnType<typeof capturePrivateScope>;
	send: () => ReturnType<typeof startSession>;
	held?: string;
}
const attempts = new Map<string, Attempt>();

function current(key: string) {
	const attempt = attempts.get(key);
	return attempt?.sameScope(true) ? attempt : undefined;
}

export function useSessionStart(key: string, temporary = false) {
	const capability = useCapabilities()?.session_start;
	const [, refresh] = useReducer(n => n + 1, 0);
	const held = current(key)?.held;
	const openHeld = () => {
		if (!held || current(key)?.held !== held) return;
		attempts.delete(key);
		navigate(`/s/${encodeURIComponent(held)}`);
	};
	const start = async () => {
		const input = temporary ? { temporary: true } : {};
		let attempt = current(key);
		if (attempt?.held) throw new Error(messageRuntime.t("relay.session_mentions.open_hint"));
		if (!attempt) {
			if (capability?.version !== 1 || capability.durable_idempotency !== true) return startSession(input);
			const id = crypto.randomUUID();
			attempt = { sameScope: capturePrivateScope(), send: () => startSession(input, capability, id) };
			attempts.set(key, attempt);
		}
		try {
			const result = await attempt.send();
			if (attempts.get(key) === attempt) attempts.delete(key);
			return result;
		} catch (error) {
			if (error instanceof HttpError && !retryableDelivery(error)) {
				if (error.status === 409 && error.code === "create_indeterminate") {
					const sid = error.body.session_id;
					if (typeof sid === "string" && SESSION_ID_RE.test(sid)) {
						attempt.held = sid;
						refresh();
						throw new Error(messageRuntime.t("relay.session_mentions.open_hint"));
					}
				} else if (attempts.get(key) === attempt) attempts.delete(key);
				throw error;
			}
			throw new Error(messageRuntime.t("relay.pairing.error.network"));
		}
	};
	return { start, held, openHeld };
}
