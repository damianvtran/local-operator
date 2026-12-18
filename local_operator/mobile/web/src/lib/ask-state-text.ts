/**
 * What an `askStateReading` SAYS and how it is drawn: the catalogue key for each
 * state, its glyph and its ink. The app's `ask-answer-parts.tsx` holds the same
 * table (`STATE_WORDS`, `ICON_GLYPH`, `askToneClass`, `askStripClass`); this is its
 * relay twin, so the card, the sheet's collapsed row and a refusal all read one
 * state one way.
 *
 * Four of the sentences were already `relay.asks.status.*` (delivering, late,
 * timed out, withdrawn: the same English as the app), so those keys are reused
 * rather than copied under `relay.asks.state.*`.
 */
import type { MessageKey, Translator } from "../i18n/keys.gen";
import { type AskStateIcon, type AskStateKey, type AskStateReading, type AskStateTone } from "./ask-state";
import { durationLabel } from "./asks";

const STATE_WORDS = {
	open: "relay.asks.state.open",
	open_overdue: "relay.asks.state.open_overdue",
	delivering: "relay.asks.status.delivering",
	answered: "relay.asks.state.answered",
	answered_desktop: "relay.asks.state.answered_desktop",
	answered_terminal: "relay.asks.state.answered_terminal",
	answered_remote: "relay.asks.state.answered_remote",
	late: "relay.asks.status.late",
	timed_out: "relay.asks.status.timed_out",
	declined: "relay.asks.state.declined",
	dismissed: "relay.asks.state.dismissed",
	withdrawn: "relay.asks.status.withdrawn",
	expired: "relay.asks.state.expired",
	not_sent: "relay.asks.state.not_sent",
} as const satisfies Record<Exclude<AskStateKey, "unknown">, MessageKey>;

/** The reading's words. `status` is the wire word, used only for a state this
 *  build does not know (it is said as given, never as a known one). */
export function askStateWords(reading: AskStateReading, status: string, t: Translator): string {
	if (reading.state === "unknown") {
		return t("relay.asks.state.unknown", { status: status.replace(/_/g, " ") });
	}
	if (reading.state === "open" && reading.remainingMs !== null) {
		return t("relay.asks.state.open_in", { duration: durationLabel(reading.remainingMs, t) });
	}
	return t(STATE_WORDS[reading.state]);
}

/** Decorative: the words carry the meaning, so the glyph is `aria-hidden`. */
export const ASK_STATE_GLYPH: Record<AskStateIcon, string> = {
	dot: "●",
	spinner: "⟳",
	check: "✓",
	check_device: "✓",
	timer: "⏱",
	blocked: "⊘",
	undo: "↩",
	alert: "!",
};

/** The tone's ink. Green and amber carry meaning, so they take the success and
 *  warning text roles; grey is the quiet register and red the failure one. */
export function askStateInk(tone: AskStateTone): string {
	return tone === "green"
		? "text-success"
		: tone === "amber"
			? "text-warning"
			: tone === "red"
				? "text-danger"
				: "text-ink-dim";
}

/** The tinted container a state that is not "waiting" is the card's headline in. */
export function askStateStrip(tone: AskStateTone): string {
	return tone === "green"
		? "border-success-border bg-success-wash"
		: tone === "amber"
			? "border-warning-border bg-warning-wash"
			: tone === "red"
				? "border-danger-border bg-danger-wash"
				: "border-hairline bg-elevated";
}
