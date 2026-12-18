// Every reading is said ONE way: the words, the glyph and the ink come from the same table
// the card, the collapsed row and a refusal share (design spec §5).
import { describe, expect, it } from "vitest";
import { messageRuntime } from "../store";
import { type AskStateRow, askStateReading } from "./ask-state";
import { ASK_STATE_GLYPH, askStateInk, askStateStrip, askStateWords } from "./ask-state-text";

const NOW = 1_000_000;
const words = (row: AskStateRow, opts: { answeredHere?: boolean; notSent?: boolean } = {}) => {
	const reading = askStateReading(row, { now: NOW, ...opts });
	/* The duration unit is spaced with a no-break space; compare with a plain one. */
	return `${ASK_STATE_GLYPH[reading.icon]} ${askStateWords(reading, String(row.status), messageRuntime.t)}`.replace(/\u00a0/g, " ");
};

describe("the shared state vocabulary", () => {
	it("says each state with the app's words and glyph", () => {
		expect(words({ status: "open", expires_at: NOW + 41 * 60_000 })).toBe("● Waiting · expires in 41 m");
		expect(words({ status: "open" })).toBe("● Waiting");
		expect(words({ status: "open", expires_at: NOW - 1 })).toBe("⏱ Waiting · deadline passed");
		expect(words({ status: "answered", delivered: false })).toBe("⟳ Answered — delivering");
		expect(words({ status: "answered", delivered: true })).toBe("✓ Answered");
		expect(words({ status: "answered", delivered: true, answered_by: { surface: "desktop" } })).toBe("✓ Answered on your desktop");
		expect(words({ status: "answered", delivered: true, answered_by: { surface: "terminal" } })).toBe("✓ Answered in your terminal");
		expect(words({ status: "answered", delivered: true, answered_by: { surface: "remote" } })).toBe("✓ Answered on another phone or the web");
		expect(words({ status: "late" })).toBe("⏱ Answered late — the agent was told");
		expect(words({ status: "timed_out" })).toBe("⏱ Timed out — the agent goes ahead without your answer");
		expect(words({ status: "declined" })).toBe("⊘ Declined — the agent decides on its own");
		expect(words({ status: "dismissed" })).toBe("⊘ Dismissed");
		expect(words({ status: "withdrawn" })).toBe("↩ Withdrawn — the agent no longer needs an answer");
		expect(words({ status: "expired" })).toBe("⏱ Too old to answer");
		expect(words({ status: "open" }, { notSent: true })).toBe("! Not sent — you're offline. Retry");
		expect(words({ status: "from_the_future" })).toBe("● Status: from the future");
	});
	it("reads this page's own answer as Answered, not 'on another phone or the web'", () => {
		expect(words({ status: "answered", delivered: true, answered_by: { surface: "remote" } }, { answeredHere: true })).toBe("✓ Answered");
	});
	it("inks green and amber as meaning, grey as quiet, red as failure, and tints a strip to match", () => {
		expect(askStateInk("green")).toBe("text-success");
		expect(askStateInk("amber")).toBe("text-warning");
		expect(askStateInk("grey")).toBe("text-ink-dim");
		expect(askStateInk("red")).toBe("text-danger");
		expect(askStateStrip("amber")).toContain("bg-warning-wash");
		expect(askStateStrip("red")).toContain("border-danger-border");
	});
});
