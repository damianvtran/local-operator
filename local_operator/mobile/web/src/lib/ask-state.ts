/**
 * One vocabulary for how an ask is doing, as catalogue KEYS: the icon, the ink and
 * the state word every surface draws. A port of
 * `src/features/session/ask-state.ts` in local-operator-mobile (the app's copy is
 * canonical; design spec §5; the late-answer and timed-out rulings are the
 * operator's, 2026-12-17). Run against the same `ask-rules.vectors.json`.
 *
 * No words here: `state` is the key a catalogue translates. This arrival layer
 * does not draw it yet — the sheet queue (a later PR) does — but the vectors pin
 * it now so the two surfaces cannot fork the table before then.
 *
 * WHO ANSWERED. The runtime stamps `answered_by.surface` with `desktop`,
 * `terminal`/`tui`, `phone`, or `remote`. `phone` is an answer a paired phone SIGNED
 * (docs/mobile.md, "Signed ask answers"). `remote` is every other phone and relay-page
 * answer, so for those "another phone" and "the web" are not distinguishable from the
 * wire; a client knows only whether IT sent the answer (`answeredHere`).
 * `phone` is not in the shared vectors yet (`ask-state.test.ts` covers it): the app owns
 * that file and gets the case with the change that lets a phone sign.
 */

export type AskStateIcon =
	| "dot"
	| "spinner"
	| "check"
	| "check_device"
	| "timer"
	| "blocked"
	| "undo"
	| "alert";
export type AskStateTone = "green" | "amber" | "grey" | "red";
export type AskStateKey =
	| "open"
	| "open_overdue"
	| "delivering"
	| "answered"
	| "answered_desktop"
	| "answered_terminal"
	| "answered_phone"
	| "answered_remote"
	| "late"
	| "declined"
	| "dismissed"
	| "timed_out"
	| "withdrawn"
	| "expired"
	| "not_sent"
	| "unknown";

export interface AskStateReading {
	icon: AskStateIcon;
	tone: AskStateTone;
	state: AskStateKey;
	/** Milliseconds to the deadline for an open ask with one; else `null`. */
	remainingMs: number | null;
}

export interface AskStateRow {
	status?: string;
	delivered?: boolean;
	expires_at?: number;
	answered_by?: { surface?: unknown } | null;
}

const reading = (
	icon: AskStateIcon,
	tone: AskStateTone,
	state: AskStateKey,
	remainingMs: number | null = null,
): AskStateReading => ({ icon, tone, state, remainingMs });

/** Where else an answer was given; `null` for a label that says nothing usable. */
const elsewhere = (surface: unknown): AskStateKey | null => {
	switch (surface) {
		case "desktop":
			return "answered_desktop";
		case "terminal":
		case "tui":
			return "answered_terminal";
		case "phone":
			return "answered_phone";
		case "remote":
			return "answered_remote";
		default:
			return null;
	}
};

/**
 * The reading for one ask at `now` (epoch ms, the client clock). `notSent` is the
 * client's own fact and outranks the wire; an open ask past its deadline is
 * `open_overdue` (amber, controls stay — the runtime decides); `answered` without
 * `delivered` is `delivering` whoever answered; a status from a newer runtime
 * reads `unknown`, never as a known one.
 */
export function askStateReading(
	row: AskStateRow,
	opts: { now: number; answeredHere?: boolean; notSent?: boolean },
): AskStateReading {
	if (opts.notSent === true) return reading("alert", "red", "not_sent");
	const status = String(row.status || "open");
	switch (status) {
		case "open": {
			const expires = Number(row.expires_at) || 0;
			if (expires <= 0) return reading("dot", "green", "open");
			const left = expires - opts.now;
			return left > 0
				? reading("dot", "green", "open", left)
				: reading("timer", "amber", "open_overdue", left);
		}
		case "answered": {
			if (row.delivered !== true) return reading("spinner", "green", "delivering");
			const other = opts.answeredHere === true ? null : elsewhere(row.answered_by?.surface);
			return other === null
				? reading("check", "green", "answered")
				: reading("check_device", "green", other);
		}
		case "late":
			return reading("timer", "amber", "late");
		case "timed_out":
			return reading("timer", "amber", "timed_out");
		case "declined":
			return reading("blocked", "grey", "declined");
		case "dismissed":
			return reading("blocked", "grey", "dismissed");
		case "withdrawn":
			return reading("undo", "grey", "withdrawn");
		case "expired":
			return reading("timer", "grey", "expired");
		default:
			return reading("dot", "grey", "unknown");
	}
}
