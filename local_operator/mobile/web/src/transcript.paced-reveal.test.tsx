// @vitest-environment happy-dom
import { act, cleanup, render } from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AssistantContent } from "./components/inline-ui";
import { Markdown } from "./components/markdown";
import { Transcript } from "./components/transcript";
import { MAX_LAG_MS, FRAME_MS } from "./lib/paced-reveal";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { projectionRevealEpoch, retainProjectionStream, useProjection } from "./store";
import type { TranscriptEntry } from "./types";

/* The word-by-word release in front of the fade (`lib/paced-reveal.ts`,
   `lib/use-paced-text.ts`): the contract the operator asked for is that
   streamed text flows instead of landing in lumps, WITHOUT ever changing what
   the answer finally says. Each test pins one clause of that contract. */

const SID = "paced-reveal-fixture";
const row = (id: string, text: string, overrides: Partial<TranscriptEntry> = {}): TranscriptEntry => ({
	id, text, kind: "assistant", final: false, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {}, ...overrides,
});
const history = row("history", "Previous answer", { final: true });
const anchor = (id: string) => document.querySelector(`[data-completion-anchor="${id}"]`);
const noPreference = Object.assign(new EventTarget(), { matches: true });

function Probe() {
	const { projection, connected } = useProjection(SID);
	useEffect(() => retainProjectionStream(SID), []);
	return projection && <Transcript pid={SID} entries={projection.transcript} streaming={projection.streaming}
		inlineUi={projection.inline_ui} revealEpoch={projectionRevealEpoch(projection, connected)} />;
}

async function frame(source: Stream, version: number, entries: TranscriptEntry[], streaming = true) {
	await act(async () => {
		source.emit("projection", { session_id: SID, pid: 42, version, streaming, transcript: entries });
		await settleStream();
	});
}
const tick = (ms = FRAME_MS) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

beforeEach(() => {
	vi.useFakeTimers();
	Stream.install();
	vi.spyOn(window, "matchMedia").mockImplementation(() => noPreference as unknown as MediaQueryList);
	noPreference.matches = true;
});

afterEach(async () => {
	cleanup();
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
	Object.defineProperty(document, "hidden", { configurable: true, value: false });
});

it("shows a new answer's first word at once and releases the rest word by word, ending byte-identical", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history]);
	const idleTimers = vi.getTimerCount();
	const burst = "Streaming answers arrive in lumps but should read as a steady flow of words.";
	await frame(source, 2, [history, row("answer", burst)]);
	// First word immediate: never an empty row, never the whole lump.
	// v3 ticks in the render that receives text, so a frame later the head of the
	// lump is already on screen: at least the first word, never the whole lump.
	expect(anchor("answer")?.textContent?.startsWith("Streaming ")).toBe(true);
	expect(anchor("answer")?.textContent?.length).toBeLessThan(burst.length);
	const seen: string[] = [];
	for (let i = 0; i < 40 && anchor("answer")?.textContent !== burst; i++) {
		await tick();
		seen.push(anchor("answer")?.textContent ?? "");
	}
	expect(anchor("answer")?.textContent).toBe(burst);
	// More than one step, each a word-boundary prefix of the received text.
	expect(new Set(seen).size).toBeGreaterThan(2);
	// Every step is a prefix of the received text (partial words are released
	// since v3: the model emitted them too; only markup cuts are held).
	for (const shown of seen) expect(burst.startsWith(shown)).toBe(true);
	// A growing answer keeps pacing only what arrives after what is on screen.
	await frame(source, 3, [history, row("answer", `${burst} And a second burst of words.`)]);
	expect((anchor("answer")?.textContent ?? "").startsWith(burst)).toBe(true);
	expect(anchor("answer")?.textContent).not.toBe(`${burst} And a second burst of words.`);
	// Final: the held-back tail keeps draining (and fading, see the D1 test) and
	// ends byte-identical with no timer left; it is bounded by MAX_LAG_MS.
	await frame(source, 4, [history, row("answer", `${burst} And a second burst of words.`, { final: true })], false);
	for (let i = 0; i < 40 && anchor("answer")?.textContent !== `${burst} And a second burst of words.`; i++) await tick();
	expect(anchor("answer")?.textContent).toBe(`${burst} And a second burst of words.`);
	await tick(MAX_LAG_MS);
	expect(vi.getTimerCount()).toBe(idleTimers);
});

it("never paces under reduced motion: the received text is the text on screen", async () => {
	noPreference.matches = false;
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history]);
	const idleTimers = vi.getTimerCount();
	const burst = "Reduced motion readers get every word at once without any held back text.";
	await frame(source, 2, [history, row("answer", burst)]);
	expect(anchor("answer")?.textContent).toBe(burst);
	expect(vi.getTimerCount()).toBe(idleTimers);
});

it("does not hold back a row that mounts mid-stream, only what arrives afterwards", () => {
	const seed = "Already on screen before the first live frame arrived.";
	const view = render(<Markdown text={seed} />);
	view.rerender(<Markdown text={seed} live />);
	expect(view.container.textContent).toBe(seed);
	view.rerender(<Markdown text={`${seed} Then a burst of newly arrived words follows.`} live />);
	expect(view.container.textContent?.startsWith(seed)).toBe(true);
	expect(view.container.textContent).not.toBe(`${seed} Then a burst of newly arrived words follows.`);
});

it("shows a correction at once instead of replaying the pace", async () => {
	const view = render(<Markdown text="First draft of an answer that is long enough " live />);
	view.rerender(<Markdown text="First draft of an answer that is long enough to pace the tail words " live />);
	view.rerender(<Markdown text="A different corrected answer replaces the draft entirely " live />);
	expect(view.container.textContent).toBe("A different corrected answer replaces the draft entirely ");
});

it("releases the backlog when the tab is hidden and when the reader selects the answer", async () => {
	const text = `${"lorem ipsum dolor ".repeat(30)}end`;
	const view = render(<Markdown text="lorem " live />);
	view.rerender(<Markdown text={text} live />);
	expect(view.container.textContent?.length).toBeLessThan(text.length);
	Object.defineProperty(document, "hidden", { configurable: true, value: true });
	await tick();
	expect(view.container.textContent).toBe(text);
	Object.defineProperty(document, "hidden", { configurable: true, value: false });

	const next = `${text} ${"more words arrive ".repeat(20)}tail`;
	view.rerender(<Markdown text={next} live />);
	expect(view.container.textContent?.length).toBeLessThan(next.length);
	const node = document.createTreeWalker(view.container, NodeFilter.SHOW_TEXT).nextNode()!;
	document.getSelection()!.setBaseAndExtent(node, 0, node, 5);
	await tick();
	expect(view.container.textContent).toBe(next);
});

it("clears its timer on unmount mid-reveal", async () => {
	const idleTimers = vi.getTimerCount();
	const view = render(<Markdown text="Hello " live />);
	view.rerender(<Markdown text={`Hello ${"words ".repeat(60)}`} live />);
	expect(vi.getTimerCount()).toBeGreaterThan(idleTimers);
	view.unmount();
	expect(vi.getTimerCount()).toBe(idleTimers);
});

/* ---- Round 1 remediation ------------------------------------------------ */

const LONG = "Paced streams grow between snapshots and a reader pinned to the bottom has to keep up with every word of it, ";

it("keeps a pinned reader at the bottom while paced text grows between snapshots (M1/Q1)", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history]);
	const scroller = document.querySelector<HTMLElement>(".lo-scroll")!;
	// happy-dom has no layout: model the one fact the follow depends on, a
	// scroll height that is proportional to the text DRAWN (not received).
	let top = 0;
	const writes: number[] = [];
	Object.defineProperty(scroller, "scrollHeight", { configurable: true, get: () => (scroller.textContent ?? "").length * 4 });
	Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 300 });
	Object.defineProperty(scroller, "scrollTop", { configurable: true, get: () => top, set: (value: number) => { top = value; writes.push(value); } });
	const fromBottom = () => scroller.scrollHeight - scroller.clientHeight - top;

	await frame(source, 2, [history, row("answer", LONG.repeat(2))]);
	const afterSnapshot = writes.length;
	const distances: number[] = [];
	for (let i = 0; i < 12; i++) { await tick(); distances.push(fromBottom()); }
	// Text really grew in those ticks (else this proves nothing) ...
	expect((anchor("answer")?.textContent ?? "").length).toBeGreaterThan(LONG.length / 2);
	// ... and every paced commit re-followed the tail: never a pixel below the fold.
	expect(writes.length).toBeGreaterThan(afterSnapshot + 3);
	expect(Math.max(...distances)).toBeLessThanOrEqual(0);
});

it("leaves a reader who scrolled away alone while paced text grows (M1/Q1 control)", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history]);
	const scroller = document.querySelector<HTMLElement>(".lo-scroll")!;
	let top = 0;
	const writes: number[] = [];
	Object.defineProperty(scroller, "scrollHeight", { configurable: true, get: () => 5000 + (scroller.textContent ?? "").length * 4 });
	Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 300 });
	Object.defineProperty(scroller, "scrollTop", { configurable: true, get: () => top, set: (value: number) => { top = value; writes.push(value); } });
	top = 1000; // far above the tail
	act(() => { scroller.dispatchEvent(new Event("scroll")); });
	await frame(source, 2, [history, row("answer", LONG.repeat(2))]);
	// The row-hold logic may legitimately move a reader on a snapshot; what this
	// pins is that the PACED ticks after it write nothing.
	const held = top;
	writes.length = 0;
	for (let i = 0; i < 12; i++) await tick();
	expect((anchor("answer")?.textContent ?? "").length).toBeGreaterThan(LONG.length / 2);
	expect(writes).toEqual([]);
	expect(top).toBe(held);
});

describe("the end of an answer (D1)", () => {
	const effects: { text: string; cancel: ReturnType<typeof vi.fn>; target: HTMLElement; effect: { target: HTMLElement } }[] = [];
	const originalAnimate = Object.getOwnPropertyDescriptor(Element.prototype, "animate");
	const originalGetAnimations = Object.getOwnPropertyDescriptor(Element.prototype, "getAnimations");
	const restore = (name: string, original: PropertyDescriptor | undefined) => {
		if (original) Object.defineProperty(Element.prototype, name, original);
		else Reflect.deleteProperty(Element.prototype, name);
	};

	beforeEach(() => {
		effects.length = 0;
		// A WAAPI stand-in that records each fade and honours cancel(), 240 ms like TEXT_FADE.
		Object.defineProperty(Element.prototype, "animate", { configurable: true, value(this: HTMLElement) {
			let timer: ReturnType<typeof setTimeout>;
			let reject!: (reason: unknown) => void;
			const finished = new Promise<void>((resolve, rejected) => { timer = setTimeout(resolve, 240); reject = rejected; });
			void finished.catch(() => undefined);
			const cancel = vi.fn(() => { clearTimeout(timer); reject(new DOMException("cancelled", "AbortError")); });
			const effect = { target: this, effect: { target: this }, text: this.textContent ?? "", id: "", finished, cancel };
			effects.push(effect);
			return effect;
		} });
		Object.defineProperty(Element.prototype, "getAnimations", { configurable: true, value(this: HTMLElement, { subtree } = { subtree: false }) {
			return effects.filter((effect) => !effect.cancel.mock.calls.length && (this === effect.target || (subtree && this.contains(effect.target))));
		} });
	});
	afterEach(() => { restore("animate", originalAnimate); restore("getAnimations", originalGetAnimations); });

	// The row's own arrival fade (target = the anchor) is retired by the first
	// advancing snapshot by design; only the TEXT fades must survive the end.
	const cancelledTextFades = () => effects.filter((effect) => !effect.target.hasAttribute("data-completion-anchor") && effect.cancel.mock.calls.length > 0);

	it("fades the tail it had held back, cancels no running fade, and ends byte-identical", async () => {
		render(<Probe />);
		await settleStream();
		const source = Stream.instances[0];
		await frame(source, 1, [history]);
		const head = "Opening words stream in first. ";
		const tail = "The closing lines of the answer arrive in one last lump that the pacer still holds back when the row turns final.";
		await frame(source, 2, [history, row("answer", head)]);
		await tick(); await tick();
		const finalText = `${head}${tail}`;
		await frame(source, 3, [history, row("answer", finalText)]);
		const fadedBeforeFinal = effects.length;
		expect(anchor("answer")?.textContent?.length).toBeLessThan(finalText.length);
		// The row turns final with most of the tail still held back.
		await frame(source, 4, [history, row("answer", finalText, { final: true })], false);
		expect(anchor("answer")?.textContent).not.toBe(finalText);
		expect(cancelledTextFades()).toHaveLength(0);
		for (let i = 0; i < 40 && anchor("answer")?.textContent !== finalText; i++) {
			await tick();
			expect(cancelledTextFades()).toHaveLength(0);
		}
		expect(anchor("answer")?.textContent).toBe(finalText);
		// The tail's words were drawn under a fade, not dumped: the LAST words faded.
		const faded = effects.slice(fadedBeforeFinal).map((effect) => effect.text).join("");
		expect(faded.length).toBeGreaterThan(tail.length / 2);
		expect(effects.at(-1)?.text.trim().endsWith("final.")).toBe(true);
		await tick(300);
		expect(anchor("answer")?.textContent).toBe(finalText);
	});

	it("still releases a final row's backlog at once when the tab is hidden or under reduced motion", async () => {
		const text = `${"lorem ipsum dolor ".repeat(30)}end`;
		const view = render(<Markdown text="lorem " live />);
		view.rerender(<Markdown text={text} live />);
		view.rerender(<Markdown text={text} />);
		expect(view.container.textContent?.length).toBeLessThan(text.length);
		Object.defineProperty(document, "hidden", { configurable: true, value: true });
		await tick();
		expect(view.container.textContent).toBe(text);
		Object.defineProperty(document, "hidden", { configurable: true, value: false });
		noPreference.matches = false;
		const second = render(<Markdown text="lorem " live />);
		second.rerender(<Markdown text={text} live />);
		second.rerender(<Markdown text={text} />);
		expect(second.container.textContent).toBe(text);
	});
});

it("paces only the LAST prose segment of an inline-UI answer (Q4/m3)", async () => {
	const ui = { kind: "ui" as const, value: { type: "table" as const, title: "T", columns: ["a"], rows: [["1"]] } };
	const earlier = `${"Earlier prose that is already complete and must show whole ".repeat(3)}`;
	const later = "Tail ";
	const overlay = (tail: string) => [{ kind: "markdown" as const, text: earlier }, ui, { kind: "markdown" as const, text: tail }];
	const view = render(<AssistantContent text={`${earlier}${later}`} overlay={overlay(later)} live />);
	// A longer earlier segment arrives in one lump alongside the tail's growth.
	const grown = `${earlier}${"and some more complete earlier words ".repeat(4)}`;
	const tailText = `${later}${"and the tail keeps arriving in a lump of words ".repeat(4)}`;
	view.rerender(<AssistantContent text={`${grown}${tailText}`} overlay={[{ kind: "markdown", text: grown }, ui, { kind: "markdown", text: tailText }]} live />);
	const prose = Array.from(view.container.querySelectorAll<HTMLElement>(":scope > div > div")).filter((node) => node.textContent?.includes("arlier"));
	expect(prose[0].textContent).toBe(grown);
	const last = view.container.querySelectorAll<HTMLElement>(":scope > div > div");
	expect(last[last.length - 1].textContent?.length).toBeLessThan(tailText.length);
});
