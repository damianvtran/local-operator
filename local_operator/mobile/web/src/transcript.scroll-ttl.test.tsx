// @vitest-environment happy-dom
//
// Memorized scroll positions expire five minutes after they were MEASURED.
// Fresh positions restore mid-history and stay unpinned when rows arrive;
// expired (exact TTL boundary included) and legacy timestamp-less offsets open
// at the tail and keep following it. Geometry is stubbed on the DOM prototypes
// BEFORE mount (3000px content, 500px viewport -> max scrollTop 2500), with
// change-only `scroll` dispatch so the mount bottom-pin fires `onScroll` and
// overwrites sessionStorage with the bottom offset BEFORE the restore rAF
// runs — the real ordering that requires reading storage before rAF.
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { CONVERSATION_SCROLL_TTL_MS } from "./lib/scroll-memory";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

const T0 = 1_800_000_000_000;
const SCROLL_HEIGHT = 3000;
const CLIENT_HEIGHT = 500;
const MAX_SCROLL_TOP = SCROLL_HEIGHT - CLIENT_HEIGHT;
const SAVED = 1200;

function entry(id: string, kind: TranscriptEntry["kind"], text: string): TranscriptEntry {
	return {
		id,
		kind,
		text,
		tool_call_id: "",
		tool_name: "",
		tool_state: "done",
		summary: "",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: {},
		final: true,
	};
}

const rows = [
	entry("a", "user", "first question"),
	entry("b", "assistant", "first answer"),
	entry("c", "user", "second question"),
];

const scrollKeyFor = (pid: string) => `${pid}:root`;

function seedSaved(scrollKey: string, scrollTop: number, savedAt?: number) {
	sessionStorage.setItem(`lo-mobile-scroll:${scrollKey}`, String(scrollTop));
	if (savedAt !== undefined) sessionStorage.setItem(`lo-mobile-scroll-at:${scrollKey}`, String(savedAt));
}

function scroller(container: HTMLElement): HTMLElement {
	return container.querySelector<HTMLElement>(".lo-scroll")!;
}

async function flushFrames() {
	await act(async () => {
		await new Promise<void>((resolve) => {
			requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
		});
	});
}

/** Fixed content offsets per anchor id; viewport position is `offset - scrollTop`
 *  so a pure scroll cancels to a zero delta in the transcript's anchor hold. */
function stubRects() {
	const offsets = new Map<string, number>();
	vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
		const id = this.getAttribute("data-completion-anchor");
		const el = this.closest<HTMLElement>(".lo-scroll");
		if (id === null || !el) return { top: 0, bottom: 0, height: 0 } as DOMRect;
		if (!offsets.has(id)) offsets.set(id, 400 * (offsets.size + 1));
		const top = (offsets.get(id) ?? 0) - el.scrollTop;
		return { top, bottom: top, height: 0 } as DOMRect;
	});
}

/** Clamping box for `.lo-scroll` (other elements keep native geometry). The
 *  setter clamps to `[0, scrollHeight - clientHeight]` and dispatches `scroll`
 *  only when the offset moves, as the browser does. */
function stubScrollerGeometry(): () => void {
	const tops = new WeakMap<Element, number>();
	const elProto = Element.prototype;
	const htmlProto = HTMLElement.prototype;
	const origScrollHeight = Object.getOwnPropertyDescriptor(elProto, "scrollHeight")!;
	const origClientHeight = Object.getOwnPropertyDescriptor(htmlProto, "clientHeight")!;
	const origScrollTop = Object.getOwnPropertyDescriptor(elProto, "scrollTop")!;
	const isScroller = (node: Element) => node.classList.contains("lo-scroll");
	const topOf = (node: Element) => tops.get(node) ?? origScrollTop.get!.call(node) ?? 0;

	Object.defineProperty(elProto, "scrollHeight", {
		configurable: true,
		get(this: Element) {
			return isScroller(this) ? SCROLL_HEIGHT : origScrollHeight.get!.call(this);
		},
	});
	Object.defineProperty(htmlProto, "clientHeight", {
		configurable: true,
		get(this: HTMLElement) {
			return isScroller(this) ? CLIENT_HEIGHT : origClientHeight.get!.call(this);
		},
	});
	Object.defineProperty(elProto, "scrollTop", {
		configurable: true,
		get(this: Element) {
			return isScroller(this) ? topOf(this) : origScrollTop.get!.call(this);
		},
		set(this: Element, value: number) {
			if (!isScroller(this)) {
				origScrollTop.set!.call(this, value);
				return;
			}
			const max = this.scrollHeight - this.clientHeight;
			const next = Math.max(0, Math.min(value, max));
			const prev = topOf(this);
			tops.set(this, next);
			if (next !== prev) this.dispatchEvent(new Event("scroll"));
		},
	});

	return () => {
		Object.defineProperty(elProto, "scrollHeight", origScrollHeight);
		Object.defineProperty(htmlProto, "clientHeight", origClientHeight);
		Object.defineProperty(elProto, "scrollTop", origScrollTop);
	};
}

let restoreGeometry: () => void = () => {};

beforeEach(() => {
	sessionStorage.clear();
	vi.spyOn(Date, "now").mockReturnValue(T0);
	restoreGeometry = stubScrollerGeometry();
});

afterEach(() => {
	cleanup();
	restoreGeometry();
	sessionStorage.clear();
	vi.restoreAllMocks();
});

describe("conversation scroll memory TTL", () => {
	it("restores a fresh position within TTL and holds it when new rows arrive", async () => {
		stubRects();
		seedSaved(scrollKeyFor("fresh"), SAVED, T0 - 60_000);
		const view = render(<Transcript pid="fresh" entries={rows} />);
		const el = scroller(view.container);
		await flushFrames();
		expect(el.scrollTop).toBe(SAVED);

		view.rerender(<Transcript pid="fresh" entries={[...rows, entry("d", "assistant", "new answer")]} />);
		await flushFrames();
		expect(el.scrollTop).toBe(SAVED);
		expect(el.scrollHeight - el.scrollTop - el.clientHeight).toBeGreaterThan(48);
	});

	it.each([
		["at the exact TTL boundary", T0 - CONVERSATION_SCROLL_TTL_MS],
		["past the TTL", T0 - CONVERSATION_SCROLL_TTL_MS - 60_000],
	])("opens at the bottom and follows new rows when saved %s", async (_label, savedAt) => {
		stubRects();
		seedSaved(scrollKeyFor("expired"), SAVED, savedAt);
		const view = render(<Transcript pid="expired" entries={rows} />);
		const el = scroller(view.container);
		await flushFrames();
		expect(el.scrollTop).not.toBe(SAVED);
		expect(el.scrollTop).toBe(MAX_SCROLL_TOP);
		expect(el.scrollHeight - el.scrollTop - el.clientHeight).toBe(0);

		view.rerender(<Transcript pid="expired" entries={[...rows, entry("d", "assistant", "new answer")]} />);
		await flushFrames();
		expect(el.scrollTop).toBe(MAX_SCROLL_TOP);
		expect(el.scrollHeight - el.scrollTop - el.clientHeight).toBe(0);
	});

	it("opens a legacy offset-only entry without a timestamp at the bottom", async () => {
		stubRects();
		seedSaved(scrollKeyFor("legacy"), SAVED);
		const view = render(<Transcript pid="legacy" entries={rows} />);
		const el = scroller(view.container);
		await flushFrames();
		expect(el.scrollTop).not.toBe(SAVED);
		expect(el.scrollTop).toBe(MAX_SCROLL_TOP);
	});

	it("records both offset and measurement timestamp on a real scroll", async () => {
		stubRects();
		const pid = "scroll-writes";
		const key = scrollKeyFor(pid);
		const view = render(<Transcript pid={pid} entries={rows} />);
		const el = scroller(view.container);
		await flushFrames();
		// Clear whatever the mount pin's own scroll recorded so this can only
		// pass if THIS gesture wrote both keys.
		sessionStorage.clear();

		act(() => {
			el.scrollTop = SAVED;
			fireEvent.scroll(el);
		});
		expect(sessionStorage.getItem(`lo-mobile-scroll:${key}`)).toBe("1200");
		expect(sessionStorage.getItem(`lo-mobile-scroll-at:${key}`)).toBe(String(T0));
	});
});
