// @vitest-environment happy-dom
//
// The asks sheet's QUEUE (ask revamp PR 3b): the `1 of N` stepper, the Step | List
// toggle, the pinned ask, the walk after a send, the title, the strip for questions
// that arrive under the open sheet, and what a send in flight holds still. The pure
// rules are in `lib/ask-queue.test.ts`; this drives the sheet that applies them.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsksSheet } from "./components/asks-sheet";
import { noteAskArrivals, resetAskSheetPresence } from "./lib/ask-sheet-presence";
import type { PendingAsk } from "./types";
import { chooseMenu } from "./ask-test-utils";

vi.mock("./api", () => ({
	getAsks: vi.fn(async () => ({ asks: [] })),
	sendCommand: vi.fn(async () => ({ ok: true, detail: "answered" })),
}));
let revision = 0;
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useSessions: () => ({ sessions: [], connected: true, revision: 0 }),
		useProjection: () => ({ projection: null, connected: true }),
		useAsksRevision: () => revision,
	};
});
const { getAsks, sendCommand } = await import("./api");
const reads = getAsks as ReturnType<typeof vi.fn>;
const sends = sendCommand as ReturnType<typeof vi.fn>;

function ask(id: string, patch: Partial<PendingAsk> = {}): PendingAsk {
	return {
		ask_id: id,
		session_id: "mine",
		cwd: "/tmp/w",
		created_at: Number(id.replace(/\D/g, "")) || 1,
		expires_at: 0,
		timeout_s: 900,
		urgent: false,
		status: "open",
		delivered: false,
		questions: [{ id: "q1", question: `question ${id}?`, options: [], multi: false, secret: false, persist: false }],
		...patch,
	} as PendingAsk;
}
const cardId = () => screen.getByTestId("ask-card").getAttribute("data-ask-id");
const position = () => screen.getByTestId("ask-sheet-position").textContent;
const sheet = (onClose = () => {}) => <AsksSheet open onClose={onClose} currentSessionId="mine" />;
const type = (text: string) => fireEvent.change(screen.getByPlaceholderText("Your answer"), { target: { value: text } });
const send = () => fireEvent.click(screen.getByRole("button", { name: /Send answer/ }));

beforeEach(() => {
	revision = 0;
	localStorage.clear();
	reads.mockResolvedValue({ asks: [ask("a-1"), ask("a-2")] });
	sends.mockResolvedValue({ ok: true, detail: "answered" });
});
afterEach(() => {
	cleanup();
	vi.useRealTimers();
	vi.unstubAllGlobals();
	document.documentElement.style.removeProperty("font-size");
	resetAskSheetPresence();
	vi.clearAllMocks();
});

describe("the stepper", () => {
	it("reads `1 of 2`, steps with 44 px arrows, and disables the arrow with nowhere to go", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(position()).toBe("1 of 2");
		expect(cardId()).toBe("a-1");
		const previous = screen.getByRole("button", { name: "Previous question" }) as HTMLButtonElement;
		const next = screen.getByRole("button", { name: "Next question" }) as HTMLButtonElement;
		expect(previous.disabled).toBe(true);
		/* 44 CSS px, not `rem`: a rem-sized target doubles at 200 % text and crowds the header. */
		expect(next.className).toContain("size-[44px]");
		fireEvent.click(next);
		expect(cardId()).toBe("a-2");
		expect(position()).toBe("2 of 2");
		expect(next.disabled).toBe(true);
		fireEvent.click(previous);
		expect(cardId()).toBe("a-1");
	});

	it("says `1/2` at large text and keeps the full reading for a screen reader", async () => {
		document.documentElement.style.fontSize = "32px";
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(position()).toBe("1/2");
		expect(screen.getByTestId("ask-sheet-position").getAttribute("aria-label")).toBe("Question 1 of 2");
	});

	it("keeps each ask's own draft while stepping", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		type("first draft");
		fireEvent.click(screen.getByRole("button", { name: "Next question" }));
		expect((screen.getByPlaceholderText("Your answer") as HTMLInputElement).value).toBe("");
		fireEvent.click(screen.getByRole("button", { name: "Previous question" }));
		expect((screen.getByPlaceholderText("Your answer") as HTMLInputElement).value).toBe("first draft");
	});

	it("orders the waiting asks urgent first, then nearest deadline, then oldest", async () => {
		reads.mockResolvedValue({
			asks: [ask("a-5"), ask("a-4", { expires_at: 5e12 }), ask("a-3", { urgent: true }), ask("a-2", { expires_at: 4e12 })],
		});
		render(sheet());
		await screen.findByTestId("ask-card");
		const seen: string[] = [];
		for (let step = 0; step < 4; step += 1) {
			seen.push(String(cardId()));
			if (step < 3) fireEvent.click(screen.getByRole("button", { name: "Next question" }));
		}
		expect(seen).toEqual(["a-3", "a-2", "a-4", "a-5"]);
	});

	it("has no counter and no toggle with a single ask, and a swipe steps by touch only", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(screen.queryByTestId("ask-sheet-position")).toBeNull();
		expect(screen.queryByTestId("segmented")).toBeNull();
	});

	it("steps on a horizontal touch swipe, not on a mouse drag or a vertical pan", async () => {
		render(sheet());
		const card = await screen.findByTestId("ask-card");
		const area = card.parentElement as HTMLElement;
		expect(area.style.touchAction).toBe("pan-y");
		const drag = (pointerType: string, dx: number, dy: number) => {
			fireEvent.pointerDown(area, { pointerType, pointerId: 1, clientX: 200, clientY: 300 });
			fireEvent.pointerUp(area, { pointerType, pointerId: 1, clientX: 200 + dx, clientY: 300 + dy });
		};
		drag("mouse", -120, 0);
		expect(cardId()).toBe("a-1");
		drag("touch", -120, 150);
		expect(cardId()).toBe("a-1");
		drag("touch", -120, 10);
		expect(cardId()).toBe("a-2");
		drag("touch", 120, 10);
		expect(cardId()).toBe("a-1");
	});
});

describe("the Step | List toggle", () => {
	it("marks the selected segment with more than a fill: an accent underline", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(screen.getByRole("tab", { name: "Step" }).className).toContain("border-accent");
		expect(screen.getByRole("tab", { name: "List" }).className).toContain("border-transparent");
		expect(screen.getByRole("tab", { name: "Step" }).className).toContain("min-h-[44px]");
	});

	it("is a tablist: arrow keys move and select, the selected tab holds the tab stop", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		const tabs = screen.getByRole("tablist", { name: "View" });
		const step = screen.getByRole("tab", { name: "Step" });
		const list = screen.getByRole("tab", { name: "List" });
		expect(tabs).toBeTruthy();
		expect(step.getAttribute("aria-selected")).toBe("true");
		expect(step.tabIndex).toBe(0);
		expect(list.tabIndex).toBe(-1);
		fireEvent.keyDown(step, { key: "ArrowRight" });
		expect(list.getAttribute("aria-selected")).toBe("true");
		expect(screen.queryByTestId("ask-card")).toBeNull();
		expect(screen.getAllByTestId("ask-row")).toHaveLength(2);
		fireEvent.keyDown(list, { key: "ArrowLeft" });
		expect(screen.getByTestId("ask-card").getAttribute("data-ask-id")).toBe("a-1");
		expect(screen.getByRole("tabpanel").getAttribute("aria-labelledby")).toBe(step.id);
	});

	it("draws one row per ask with Timed out and Settled under their own headings, id last", async () => {
		reads.mockResolvedValue({
			asks: [ask("a-1"), ask("a-2"), ask("a-3", { status: "timed_out" }), ask("a-4", { status: "answered", delivered: true })],
		});
		render(sheet());
		await screen.findByTestId("ask-card");
		fireEvent.click(screen.getByRole("tab", { name: "List" }));
		const order = Array.from(document.querySelectorAll('[data-testid="ask-row"], h3')).map(
			(node) => node.getAttribute("data-ask-id") ?? node.textContent,
		);
		expect(order).toEqual(["a-1", "a-2", "Timed out", "a-3", "Settled", "a-4"]);
		expect(screen.getByText("2 questions waiting")).toBeTruthy();
		const row = screen.getAllByTestId("ask-row")[0];
		const foot = row.parentElement?.querySelector("[data-ask-id-copy]") as HTMLElement;
		expect(foot.getAttribute("data-ask-id-copy")).toBe("a-1");
		expect(row.compareDocumentPosition(foot) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		fireEvent.click(row);
		expect(cardId()).toBe("a-1");
	});

	it("opens on the List when nothing waits, and a timed-out ask opens on its own card with Dismiss", async () => {
		reads.mockResolvedValue({ asks: [ask("a-3", { status: "timed_out" })] });
		render(sheet());
		await screen.findByRole("heading", { name: "Timed out" });
		expect(screen.getByText("All caught up")).toBeTruthy();
		fireEvent.click(screen.getByTestId("ask-row"));
		expect(screen.getByTestId("ask-card").getAttribute("data-ask-status")).toBe("timed_out");
		expect(screen.getByRole("button", { name: /^Dismiss$/ })).toBeTruthy();
		expect(screen.queryByRole("button", { name: "Next question" })).toBeNull();
	});
});

describe("the title", () => {
	it("is the bare noun until THIS opening's read lands, and does not keep the last opening's count", async () => {
		const view = render(sheet());
		expect(screen.getByRole("dialog").getAttribute("aria-labelledby")).toBeTruthy();
		expect(screen.getByText("Questions")).toBeTruthy();
		await screen.findByText("2 questions waiting");
		view.rerender(<AsksSheet open={false} onClose={() => {}} currentSessionId="mine" />);
		let release: (() => void) | null = null;
		reads.mockImplementation(
			() => new Promise((resolve) => { release = () => resolve({ asks: [ask("a-1")] }); }),
		);
		view.rerender(sheet());
		expect(screen.getByText("Questions")).toBeTruthy();
		expect(screen.queryByText("2 questions waiting")).toBeNull();
		await act(async () => { release?.(); });
		await screen.findByText("1 question waiting");
	});
});

describe("the pinned ask", () => {
	it("keeps the card when an urgent newcomer outranks it, and re-pins to the head when the pinned ask leaves", async () => {
		const view = render(sheet());
		await screen.findByTestId("ask-card");
		expect(cardId()).toBe("a-1");
		reads.mockResolvedValue({ asks: [ask("a-9", { urgent: true }), ask("a-1"), ask("a-2")] });
		revision = 1;
		view.rerender(sheet());
		await screen.findByText("3 questions waiting");
		expect(cardId()).toBe("a-1");
		expect(position()).toBe("2 of 3");
		/* The pinned ask is answered elsewhere: the head holds the card now … */
		reads.mockResolvedValue({ asks: [ask("a-9", { urgent: true }), ask("a-2")] });
		revision = 2;
		view.rerender(sheet());
		await waitFor(() => expect(cardId()).toBe("a-9"));
		/* … and is itself pinned: the next newcomer does not take it. */
		reads.mockResolvedValue({ asks: [ask("a-8", { urgent: true, created_at: 0 }), ask("a-9", { urgent: true }), ask("a-2")] });
		revision = 3;
		view.rerender(sheet());
		await screen.findByText("3 questions waiting");
		expect(cardId()).toBe("a-9");
	});
});

describe("after a send", () => {
	beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }));

	it("says Sent, holds the card as its receipt, then moves to the next ask and clears `Next` after 4 s; the last closes the sheet", async () => {
		const onClose = vi.fn();
		render(sheet(onClose));
		await screen.findByTestId("ask-card");
		type("yes");
		send();
		const line = await screen.findByTestId("ask-sheet-after");
		expect(line.textContent).toContain("Sent · 1 of 2 done");
		/* The hold: the answered card stays, nothing on it can be sent again, and the title already counts one. */
		expect(cardId()).toBe("a-1");
		expect(screen.queryByRole("button", { name: /Send answer/ })).toBeNull();
		expect(screen.getByText("1 question waiting")).toBeTruthy();
		await act(async () => { vi.advanceTimersByTime(1300); });
		expect(cardId()).toBe("a-2");
		expect(screen.getByTestId("ask-sheet-after").textContent).toContain("Sent · 1 of 2 done · Next: a-2");
		await act(async () => { vi.advanceTimersByTime(4100); });
		expect(screen.queryByTestId("ask-sheet-after")).toBeNull();
		type("no");
		send();
		await screen.findByText("Sent · 2 of 2 done");
		await act(async () => { vi.advanceTimersByTime(1300); });
		/* The title says it, and the green strip's live region says it again. */
		expect(screen.getAllByText("All caught up")).toHaveLength(2);
		expect(onClose).not.toHaveBeenCalled();
		/* FOUR seconds: a page cannot tell a screen reader is running, and 2 s cuts its line off. */
		await act(async () => { vi.advanceTimersByTime(3500); });
		expect(onClose).not.toHaveBeenCalled();
		await act(async () => { vi.advanceTimersByTime(700); });
		expect(onClose).toHaveBeenCalledTimes(1);
	});

	it("stays open and says so under reduced motion", async () => {
		vi.stubGlobal("matchMedia", (query: string) => ({
			matches: query.includes("prefers-reduced-motion: reduce"),
			addEventListener: () => {}, removeEventListener: () => {},
		}));
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		const onClose = vi.fn();
		render(sheet(onClose));
		await screen.findByTestId("ask-card");
		type("yes");
		send();
		await screen.findByTestId("ask-sheet-after");
		await act(async () => { vi.advanceTimersByTime(8000); });
		expect(screen.getAllByText("All caught up")).toHaveLength(2);
		expect(screen.getByTestId("ask-sheet-after").textContent).toContain("All caught up");
		expect(onClose).not.toHaveBeenCalled();
	});

	it("moves on at once after a decline, and calls the count `Done`, never `Sent`", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		chooseMenu(/^Decline$/);
		await waitFor(() => expect(cardId()).toBe("a-2"));
		/* A decline is not a send: no hold, and the line says what was done and where the
		   reader went (the app's 2b follow-up), not "Sent". */
		expect(screen.getByTestId("ask-sheet-after").textContent).toBe("✓Declined · Next: a-2");
		type("yes");
		send();
		const line = await screen.findByTestId("ask-sheet-after");
		expect(line.textContent).toBe("✓Done");
		expect(line.textContent).not.toContain("Sent");
	});

	it("holds the arrows, the toggle, Show and the swipe while a send is in flight", async () => {
		let finish: (() => void) | null = null;
		sends.mockImplementation(() => new Promise((resolve) => { finish = () => resolve({ ok: true, detail: "answered" }); }));
		render(sheet());
		await screen.findByTestId("ask-card");
		type("yes");
		send();
		await waitFor(() => expect((screen.getByRole("button", { name: "Next question" }) as HTMLButtonElement).disabled).toBe(true));
		expect((screen.getByRole("tab", { name: "List" }) as HTMLButtonElement).disabled).toBe(true);
		fireEvent.click(screen.getByRole("button", { name: "Next question" }));
		expect(cardId()).toBe("a-1");
		/* A touch swipe is held too. */
		const area = screen.getByTestId("ask-card").parentElement as HTMLElement;
		fireEvent.pointerDown(area, { pointerType: "touch", pointerId: 1, clientX: 200, clientY: 300 });
		fireEvent.pointerUp(area, { pointerType: "touch", pointerId: 1, clientX: 80, clientY: 305 });
		expect(cardId()).toBe("a-1");
		await act(async () => { finish?.(); });
	});

	it("does not restart the caught-up countdown when the parent re-renders with a new close handler", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		const first = vi.fn();
		const view = render(sheet(first));
		await screen.findByTestId("ask-card");
		type("yes");
		send();
		await screen.findByTestId("ask-sheet-after");
		await act(async () => { vi.advanceTimersByTime(1300); });
		const second = vi.fn();
		await act(async () => { vi.advanceTimersByTime(3000); });
		view.rerender(sheet(second));
		await act(async () => { vi.advanceTimersByTime(1200); });
		/* One countdown from the first render: it fires once, on the LATEST handler. */
		expect(first).not.toHaveBeenCalled();
		expect(second).toHaveBeenCalledTimes(1);
	});

	it("holds the caught-up close while a new ask's row has not been read yet", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		const onClose = vi.fn();
		render(sheet(onClose));
		await screen.findByTestId("ask-card");
		type("yes");
		send();
		await screen.findByTestId("ask-sheet-after");
		await act(async () => { vi.advanceTimersByTime(1300); });
		/* A question arrives but the re-read is slower than the close delay. */
		reads.mockImplementation(() => new Promise(() => {}));
		act(() => noteAskArrivals([{ askId: "a-9", sessionId: "mine" }]));
		await act(async () => { vi.advanceTimersByTime(6000); });
		expect(onClose).not.toHaveBeenCalled();
	});
});

describe("the panel does not resize under the open card", () => {
	const panel = () => document.querySelector(".lo-sheet-panel") as HTMLElement;
	/* The column's own pin (`--lo-vvh`), as the session screen publishes it; the panel's
	   height is a share of it, which happy-dom resolves in the computed style. */
	const height = () => `${getComputedStyle(panel()).minHeight}|${getComputedStyle(panel()).maxHeight}`;
	beforeEach(() => document.documentElement.style.setProperty("--lo-vvh", "800px"));
	afterEach(() => document.documentElement.style.removeProperty("--lo-vvh"));

	it("keeps one height across an arrival and the Sent hold", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		const fixed = height();
		const [floor, cap] = fixed.split("|");
		expect(floor).toContain("800px");
		expect(floor).toContain("0.74");
		/* A FLOOR, not an exact height: at a short column (landscape, keyboard up) the chrome is
		   taller than 0.74 of it, and a cap equal to the floor spilled the footer out of the panel
		   (390x390: Decline and Dismiss clipped). The ceiling stays the sheet's 0.85. */
		expect(cap).toContain("0.85");
		reads.mockResolvedValue({ asks: [ask("a-1"), ask("a-2"), ask("a-3")] });
		act(() => noteAskArrivals([{ askId: "a-3", sessionId: "mine" }]));
		await screen.findByTestId("ask-sheet-arrived");
		expect(height()).toBe(fixed);
		fireEvent.click(screen.getByRole("button", { name: "Show" }));
		type("yes");
		vi.useFakeTimers({ shouldAdvanceTime: true });
		send();
		await screen.findByTestId("ask-sheet-after");
		expect(height()).toBe(fixed);
	});

	it("holds a lone question's own height through the Sent hold, and is not fixed to the queue's", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		/* happy-dom lays nothing out: stand in for the browser's measurement of the resting panel. */
		const measure = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
			const h = this.classList.contains("lo-sheet-panel") ? 480 : 0;
			return { height: h, width: 0, top: 0, left: 0, right: 0, bottom: h, x: 0, y: 0, toJSON: () => ({}) } as DOMRect;
		});
		try {
			render(sheet());
			await screen.findByTestId("ask-card");
			expect(height()).not.toContain("0.74");
			expect(getComputedStyle(panel()).maxHeight).toContain("0.85");
			expect(getComputedStyle(panel()).minHeight).toBe("");
			type("yes");
			vi.useFakeTimers({ shouldAdvanceTime: true });
			send();
			await screen.findByTestId("ask-sheet-after");
			/* The Sent line goes in and the footer goes out; the panel keeps the 480 px it had
			   (it used to jump to the queue's 0.74 here: +144 px, then 300 px of white). */
			expect(getComputedStyle(panel()).minHeight).toBe("480px");
			expect(height()).not.toContain("0.74");
		} finally {
			measure.mockRestore();
		}
	});

	it("keeps the Sent / Next line's room when the line lapses, so the card does not jump up under a tap", async () => {
		vi.useFakeTimers({ shouldAdvanceTime: true });
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(screen.queryByTestId("ask-sheet-after-slot")).toBeNull();
		type("yes");
		send();
		await screen.findByTestId("ask-sheet-after");
		await act(async () => { vi.advanceTimersByTime(1300); });
		expect(screen.getByTestId("ask-sheet-after").textContent).toContain("Next: a-2");
		const before = screen.getByTestId("ask-sheet-after").textContent;
		await act(async () => { vi.advanceTimersByTime(4100); });
		expect(screen.queryByTestId("ask-sheet-after")).toBeNull();
		const slot = screen.getByTestId("ask-sheet-after-slot");
		/* Same box, invisible and off the accessibility tree: nothing is announced and nothing moves. */
		expect(slot.textContent).toContain("Next: a-2");
		expect(before).toContain("Next: a-2");
		expect(slot.getAttribute("aria-hidden")).toBe("true");
		expect(slot.className).toContain("invisible");
	});
});

describe("an arrival no read ever lists", () => {
	it("is dropped after two reads in a row miss it, so the caught-up close is not held on a Show with nothing to show", async () => {
		vi.useFakeTimers({ shouldAdvanceTime: true });
		const onClose = vi.fn();
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		render(sheet(onClose));
		await screen.findByTestId("ask-card");
		act(() => noteAskArrivals([{ askId: "a-9", sessionId: "mine" }]));
		await screen.findByTestId("ask-sheet-arrived");
		/* The first read after the cue misses it: still announced (the cue can outrun the aggregate). */
		expect(screen.getByTestId("ask-sheet-arrived")).toBeTruthy();
		await act(async () => { vi.advanceTimersByTime(1600); });
		await waitFor(() => expect(screen.queryByTestId("ask-sheet-arrived")).toBeNull());
		type("yes");
		send();
		await screen.findByText("Sent · 1 of 1 done");
		await act(async () => { vi.advanceTimersByTime(1300); });
		await act(async () => { vi.advanceTimersByTime(4100); });
		expect(onClose).toHaveBeenCalledTimes(1);
	});
});

describe("live regions exist before they have text", () => {
	it("mounts the green line's and the arrivals strip's regions empty, then fills them", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		const after = screen.getByTestId("ask-sheet-after-live");
		const arrived = screen.getByTestId("ask-sheet-arrived-live");
		expect(after.getAttribute("role")).toBe("status");
		expect(after.textContent).toBe("");
		expect(arrived.textContent).toBe("");
		act(() => noteAskArrivals([{ askId: "a-3", sessionId: "mine" }]));
		await waitFor(() => expect(arrived.textContent).toBe("1 new question arrived"));
		/* The same node, not a new one. */
		expect(screen.getByTestId("ask-sheet-arrived-live")).toBe(arrived);
	});
});

describe("a failed read in a later opening", () => {
	it("shows the bare title and no card from the last opening", async () => {
		const view = render(sheet());
		await screen.findByTestId("ask-card");
		expect(screen.getByText("2 questions waiting")).toBeTruthy();
		view.rerender(<AsksSheet open={false} onClose={() => {}} currentSessionId="mine" />);
		reads.mockRejectedValue(new Error("the ask index could not be read"));
		view.rerender(sheet());
		await screen.findByText("the ask index could not be read");
		expect(screen.getByRole("dialog", { name: "Questions" })).toBeTruthy();
		expect(screen.queryByTestId("ask-card")).toBeNull();
		expect(screen.queryByText("2 questions waiting")).toBeNull();
	});
});

describe("questions that arrive while the sheet is open", () => {
	it("draws a strip in the pinned bar, Show jumps to the first new ask and marks only it seen", async () => {
		render(sheet());
		await screen.findByTestId("ask-card");
		expect(screen.queryByTestId("ask-sheet-arrived")).toBeNull();
		reads.mockResolvedValue({ asks: [ask("a-1"), ask("a-2"), ask("a-3"), ask("a-4")] });
		act(() => noteAskArrivals([{ askId: "a-3", sessionId: "mine" }, { askId: "a-4", sessionId: "mine" }]));
		const strip = await screen.findByTestId("ask-sheet-arrived");
		expect(strip.textContent).toContain("2 new questions arrived");
		/* It sits WITH the footer, so the open card does not move. */
		expect(screen.getByTestId("asks-bar").contains(strip)).toBe(true);
		expect(cardId()).toBe("a-1");
		fireEvent.click(screen.getByRole("button", { name: "Show" }));
		expect(cardId()).toBe("a-3");
		/* The other new ask is still counted. */
		expect(screen.getByTestId("ask-sheet-arrived").textContent).toContain("1 new question arrived");
	});

	it("says nothing for another conversation's ask (its banner is held), and names the source in the drawer's sheet", async () => {
		const view = render(sheet());
		await screen.findByTestId("ask-card");
		reads.mockResolvedValue({ asks: [ask("a-1"), ask("a-2"), ask("a-7", { session_id: "other" })] });
		act(() => noteAskArrivals([{ askId: "a-7", sessionId: "other" }]));
		await act(async () => { await Promise.resolve(); });
		expect(screen.queryByTestId("ask-sheet-arrived")).toBeNull();
		view.unmount();
		resetAskSheetPresence();
		render(<AsksSheet open onClose={() => {}} currentSessionId="" />);
		await screen.findByTestId("ask-card");
		act(() => noteAskArrivals([{ askId: "a-7", sessionId: "other" }]));
		const strip = await screen.findByTestId("ask-sheet-arrived");
		expect(strip.textContent).toContain("New question from other");
	});

	it("sits under the header, not in a bar, when no card is drawn", async () => {
		reads.mockResolvedValue({ asks: [ask("a-3", { status: "timed_out" })] });
		render(sheet());
		await screen.findByRole("heading", { name: "Timed out" });
		act(() => noteAskArrivals([{ askId: "a-5", sessionId: "mine" }]));
		const strip = await screen.findByTestId("ask-sheet-arrived");
		expect(screen.queryByTestId("asks-bar")).toBeNull();
		expect(strip.closest("[role=tabpanel]")).toBeNull();
	});
});
