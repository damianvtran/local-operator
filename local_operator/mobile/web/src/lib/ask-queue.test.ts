import { afterEach, describe, expect, it } from "vitest";
import type { PendingAsk } from "../types";
import {
	afterAdvance,
	afterSent,
	autoCloseAllowed,
	currentAskId,
	newArrivals,
	stepperState,
	swipeStep,
} from "./ask-queue";
import {
	acknowledgeAskArrivals,
	askSheetPresence,
	bannerStillOwed,
	noteAskArrivals,
	registerOpenAskSheet,
	resetAskSheetPresence,
} from "./ask-sheet-presence";

const row = (ask_id: string, patch: Partial<{ expires_at: number; urgent: boolean; status: PendingAsk["status"] }> = {}) => ({
	ask_id,
	created_at: 1,
	expires_at: 0,
	urgent: false,
	status: "open" as PendingAsk["status"],
	...patch,
});
// Queue order: a-1 (urgent), a-2 (deadline 100), a-3 (older, no deadline).
const rows = [row("a-3"), row("a-2", { expires_at: 100 }), row("a-1", { urgent: true }), row("a-t", { status: "timed_out" })];

describe("currentAskId", () => {
	it("takes the head in Step, keeps a drawn pick, and keeps an unknown pick only until the read lands", () => {
		expect(currentAskId({ view: "step", picked: null, rows, loaded: true })).toBe("a-1");
		expect(currentAskId({ view: "step", picked: "a-3", rows, loaded: true })).toBe("a-3");
		expect(currentAskId({ view: "step", picked: "zzz", rows, loaded: false })).toBe("zzz");
		expect(currentAskId({ view: "step", picked: "zzz", rows, loaded: true })).toBe("a-1");
	});
	it("has no card in List unless a drawn row was expanded in place", () => {
		expect(currentAskId({ view: "list", picked: null, rows, loaded: true })).toBeNull();
		expect(currentAskId({ view: "list", picked: "a-t", rows, loaded: true })).toBe("a-t");
	});
	it("has nothing to show when nothing waits", () => {
		expect(currentAskId({ view: "step", picked: null, rows: [row("a-t", { status: "timed_out" })], loaded: true })).toBeNull();
	});
});

describe("stepperState", () => {
	it("numbers the WAITING asks in queue order, with neighbours", () => {
		expect(stepperState(rows, "a-2")).toEqual({ position: 2, total: 3, prev: "a-1", next: "a-3" });
		expect(stepperState(rows, "a-1")).toMatchObject({ position: 1, prev: null, next: "a-2" });
		expect(stepperState(rows, "a-3")).toMatchObject({ position: 3, next: null });
	});
	it("gives a timed-out ask no place and no arrows, and does not count it", () => {
		expect(stepperState(rows, "a-t")).toEqual({ position: null, total: 3, prev: null, next: null });
	});
});

describe("after a settle", () => {
	it("counts done and total from the list as it stood, then names the next waiting ask", () => {
		expect(afterSent({ rows, settledId: "a-1", done: 1 })).toEqual({ phase: "sent", askId: "a-1", done: 1, total: 3 });
		expect(afterAdvance({ rows, settledId: "a-1", done: 1 })).toEqual({
			phase: "next", askId: "a-1", done: 1, total: 3, next: "a-2",
		});
	});
	it("is caught up when the settled ask was the last waiting one (a timed-out ask is not waiting)", () => {
		const last = [row("a-1"), row("a-t", { status: "timed_out" })];
		expect(afterAdvance({ rows: last, settledId: "a-1", done: 2 })).toEqual({ phase: "done", askId: "a-1", done: 2 });
	});
});

describe("autoCloseAllowed and swipeStep", () => {
	it("stays open under reduced motion", () => {
		expect(autoCloseAllowed({ reduceMotion: false })).toBe(true);
		expect(autoCloseAllowed({ reduceMotion: true })).toBe(false);
	});
	it("steps only on a long, clearly horizontal move, toward the next ask by reading direction", () => {
		expect(swipeStep({ dx: -80, dy: 10, rtl: false })).toBe(1);
		expect(swipeStep({ dx: 80, dy: 10, rtl: false })).toBe(-1);
		expect(swipeStep({ dx: 80, dy: 10, rtl: true })).toBe(1);
		expect(swipeStep({ dx: -40, dy: 0, rtl: false })).toBe(0);
		expect(swipeStep({ dx: -80, dy: 60, rtl: false })).toBe(0);
	});
});

describe("newArrivals", () => {
	it("counts an id whose row is not drawn yet, drops acknowledged, answered and timed-out ones", () => {
		const drawn = [row("a-2"), row("a-t", { status: "timed_out" }), row("a-done", { status: "answered" })];
		expect(
			newArrivals({ arrived: ["a-new", "a-2", "a-t", "a-done", "a-seen"], acknowledged: new Set(["a-seen"]), rows: drawn }),
		).toEqual(["a-new", "a-2"]);
	});
});

describe("ask sheet presence", () => {
	afterEach(resetAskSheetPresence);
	it("records arrivals only while a sheet is open, clears them when the next opens, and keeps them after close", () => {
		noteAskArrivals([{ askId: "a-0", sessionId: "s" }]);
		expect(askSheetPresence.getState().arrived).toEqual([]);
		const close = registerOpenAskSheet("t1");
		noteAskArrivals([{ askId: "a-1", sessionId: "s-71c4" }, { askId: "a-1", sessionId: "s-71c4" }]);
		expect(askSheetPresence.getState().arrived).toEqual(["a-1"]);
		expect(askSheetPresence.getState().sessionOf["a-1"]).toBe("s-71c4");
		close();
		expect(askSheetPresence.getState().arrived).toEqual(["a-1"]);
		registerOpenAskSheet("t2");
		expect(askSheetPresence.getState().arrived).toEqual([]);
	});
	it("owes a banner unless every ask it names was shown inside the sheet", () => {
		acknowledgeAskArrivals(["a-1"]);
		const seen = askSheetPresence.getState().acknowledged;
		expect(bannerStillOwed(["a-1"], seen)).toBe(false);
		expect(bannerStillOwed(["a-1", "a-2"], seen)).toBe(true);
	});
});
