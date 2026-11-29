// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { revealText } from "./stream-reveal";

/* START ORDER ACROSS BATCHES (`stream-reveal.ts`): a small batch that arrives
   while a large one is still waiting out its per-word delays must queue behind
   it, or the newest text brightens AHEAD of older text (a dim gap mid-line).
   The queue is cosmetic and capped: it never delays text, and never by more than
   STAGGER_MAX_MS from the moment a batch is revealed. */

let clock = 1000;
const started: { batch: number; at: number }[] = [];
let batch = 0;

beforeEach(() => {
	clock = 1000; batch = 0; started.length = 0;
	vi.spyOn(performance, "now").mockImplementation(() => clock);
	vi.spyOn(window, "matchMedia").mockImplementation(() => ({ matches: true }) as MediaQueryList);
	Object.defineProperty(HTMLElement.prototype, "animate", { configurable: true, value(this: HTMLElement, _frames: unknown, options: KeyframeAnimationOptions) {
		if (this.dataset.word !== undefined) started.push({ batch, at: clock + Number(options.delay ?? 0) });
		return { finished: new Promise(() => undefined), cancel() {}, id: "" };
	} });
});
afterEach(() => { vi.restoreAllMocks(); Reflect.deleteProperty(HTMLElement.prototype, "animate"); });

const suffix = (words: number): HTMLElement => {
	const node = document.createElement("span");
	for (let i = 0; i < words; i++) { const w = document.createElement("span"); w.dataset.word = String(i); node.append(w); }
	return node;
};

describe("stagger start order across batches", () => {
	it("starts a small batch no earlier than the last word of the large batch before it", () => {
		batch = 1; revealText(suffix(40));
		clock += 8; // the next frame
		batch = 2; revealText(suffix(3));
		const large = started.filter((s) => s.batch === 1).map((s) => s.at);
		const small = started.filter((s) => s.batch === 2).map((s) => s.at);
		expect(Math.min(...small)).toBeGreaterThanOrEqual(Math.max(...large));
		const all = started.map((s) => s.at);
		expect(all).toEqual([...all].sort((a, b) => a - b)); // non-decreasing in text order
	});

	it("caps every start at the stagger bound from its own reveal, however much is queued", () => {
		for (let i = 0; i < 30; i++) { batch = i; revealText(suffix(12)); clock += 8; }
		for (const entry of started) {
			const reveal = 1000 + 8 * entry.batch;
			expect(entry.at - reveal).toBeLessThanOrEqual(60);
		}
	});

	it("does not delay a burst after a quiet spell: the first word starts at once", () => {
		batch = 1; revealText(suffix(40));
		clock += 1000;
		batch = 2; revealText(suffix(5));
		expect(started.find((s) => s.batch === 2)!.at).toBe(clock);
	});
});
