// @vitest-environment happy-dom
//
// The arrival layer's visible parts: the banner (words, urgency, 44 px targets,
// never focus), the one-shot sheet request, the bell, and the dock's stale mark.
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AskArrivalBanner, bannerAnnouncement, bannerTitle } from "./components/ask-arrival-banner";
import { AskDock } from "./components/ask-dock";
import { ASK_STALE_GRACE_MS, useAskStale } from "./lib/use-ask-stale";
import { ASK_OPEN_REQUEST_TTL_MS, clearAskOpenRequest, consumeAskOpen, onAskOpenRequest, requestAskOpen } from "./lib/ask-open-request";
import type { ArrivalCue } from "./lib/ask-foreground";
import type { PendingAsk } from "./types";

const cue = (patch: Partial<ArrivalCue> = {}): ArrivalCue => ({
	titleKey: "one", count: 1, askIds: ["a-3f07"], sessionIds: ["s-71c4"], sessionName: "Release notes",
	question: "Which sequencing do you want?", urgent: false, sameConversation: false, haptic: "light",
	announce: "polite", autoHideMs: 8000, merged: false, ...patch,
});

afterEach(() => { cleanup(); clearAskOpenRequest(); vi.useRealTimers(); });

describe("banner words", () => {
	it("names the conversation for a question from another one", () => {
		expect(bannerTitle(cue())).toBe("New question from Release notes");
	});
	it("drops the name for the conversation already on screen", () => {
		expect(bannerTitle(cue({ sameConversation: true }))).toBe("New question");
	});
	it("merges: same conversation keeps the name, mixed drops it", () => {
		expect(bannerTitle(cue({ titleKey: "many_same", count: 2 }))).toBe("2 new questions from Release notes");
		expect(bannerTitle(cue({ titleKey: "many_mixed", count: 2, sessionName: null }))).toBe("2 new questions");
	});
	it("announces Urgent first, then the title, then the question", () => {
		expect(bannerAnnouncement(cue({ urgent: true }))).toBe(
			"Urgent. New question from Release notes. Which sequencing do you want?",
		);
		expect(bannerAnnouncement(cue())).toBe("New question from Release notes. Which sequencing do you want?");
	});
});

describe("banner words, the edge cases", () => {
	it("a merged cue with no conversation name reads as the mixed form, never 'New question'", () => {
		expect(bannerTitle(cue({ titleKey: "many_same", count: 2, sessionName: null }))).toBe("2 new questions");
	});
	it("an empty question leaves the title alone: no dangling sentence break", () => {
		expect(bannerAnnouncement(cue({ question: "" }))).toBe("New question from Release notes");
		expect(bannerAnnouncement(cue({ question: "  ", urgent: true }))).toBe("Urgent. New question from Release notes");
	});
});

describe("banner layout", () => {
	const restore = () => document.documentElement.style.removeProperty("font-size");
	afterEach(restore);

	it("is one row at ordinary text, with Answer beside the words", () => {
		render(<AskArrivalBanner cue={cue()} onAnswer={() => {}} onClose={() => {}} />);
		expect(screen.getByTestId("ask-arrival").hasAttribute("data-stacked")).toBe(false);
		expect(screen.getByText("Which sequencing do you want?").className).toContain("truncate");
	});

	it("stacks at 200% text: two question lines, Answer full width, close on the title row, accent Urgent tag", () => {
		document.documentElement.style.fontSize = "32px";
		render(<AskArrivalBanner cue={cue({ urgent: true })} onAnswer={() => {}} onClose={() => {}} />);
		expect(screen.getByTestId("ask-arrival").hasAttribute("data-stacked")).toBe(true);
		expect(screen.getByText("Which sequencing do you want?").className).toContain("line-clamp-2");
		expect(screen.getByRole("button", { name: "Answer" }).className).toContain("w-full");
		const titleRow = screen.getByText("New question from Release notes").closest("div") as HTMLElement;
		expect(titleRow.querySelector('button[aria-label="Close"]')).not.toBeNull();
		expect(screen.getByText("Urgent").className).toContain("text-accent");
		expect(screen.getByText("Urgent").className).not.toContain("danger");
	});

	it("sits at the top of the VISIBLE viewport so it is on screen with the keyboard up", () => {
		const listeners: Record<string, () => void> = {};
		const vv = { offsetTop: 0, addEventListener: (type: string, fn: () => void) => (listeners[type] = fn), removeEventListener: () => {} };
		vi.stubGlobal("visualViewport", vv);
		try {
			render(<AskArrivalBanner cue={cue()} onAnswer={() => {}} onClose={() => {}} />);
			expect(screen.getByTestId("ask-arrival").style.top).toBe("0px");
			act(() => { vv.offsetTop = 120; listeners.scroll(); });
			expect(screen.getByTestId("ask-arrival").style.top).toBe("120px");
		} finally {
			vi.unstubAllGlobals();
		}
	});
});

describe("AskArrivalBanner", () => {
	it("Answer and Close are real 44 px controls, and nothing in it takes focus", () => {
		const onAnswer = vi.fn();
		const onClose = vi.fn();
		render(<AskArrivalBanner cue={cue({ urgent: true })} onAnswer={onAnswer} onClose={onClose} />);
		const answer = screen.getByRole("button", { name: "Answer" });
		const close = screen.getByRole("button", { name: "Close" });
		expect(answer.className).toContain("min-h-11");
		expect(close.className).toContain("size-11");
		expect(screen.getByText("Urgent")).toBeTruthy();
		expect(document.activeElement).toBe(document.body);
		fireEvent.click(answer);
		fireEvent.click(close);
		expect(onAnswer).toHaveBeenCalledTimes(1);
		expect(onClose).toHaveBeenCalledTimes(1);
	});

	it("a flick up closes it; a graze or a sideways drag does not", () => {
		const onClose = vi.fn();
		render(<AskArrivalBanner cue={cue()} onAnswer={() => {}} onClose={onClose} />);
		const card = screen.getByText("Which sequencing do you want?").closest("div.lo-snack") as HTMLElement;
		fireEvent.pointerDown(card, { clientX: 100, clientY: 100 });
		fireEvent.pointerUp(card, { clientX: 100, clientY: 90 });
		fireEvent.pointerDown(card, { clientX: 100, clientY: 100 });
		fireEvent.pointerUp(card, { clientX: 300, clientY: 40 });
		expect(onClose).not.toHaveBeenCalled();
		fireEvent.pointerDown(card, { clientX: 100, clientY: 100 });
		fireEvent.pointerUp(card, { clientX: 100, clientY: 60 });
		expect(onClose).toHaveBeenCalledTimes(1);
	});

	it("lets the thumb past it: the wrapper ignores pointers, only the card takes them", () => {
		render(<AskArrivalBanner cue={cue()} onAnswer={() => {}} onClose={() => {}} />);
		const wrapper = screen.getByTestId("ask-arrival");
		expect(wrapper.className).toContain("pointer-events-none");
		expect(wrapper.firstElementChild?.className).toContain("pointer-events-auto");
	});
});

describe("the sheet request", () => {
	it("is one-shot and only for the conversation it names", () => {
		requestAskOpen("s-71c4", "a-3f07");
		expect(consumeAskOpen("s-other")).toBeNull();
		expect(consumeAskOpen("s-71c4")).toBe("a-3f07");
		expect(consumeAskOpen("s-71c4")).toBeNull();
	});
	it("expires, so a route that never opened cannot open a sheet minutes later", () => {
		requestAskOpen("s-71c4", "a-3f07", 1_000);
		expect(consumeAskOpen("s-71c4", 1_000 + ASK_OPEN_REQUEST_TTL_MS + 1)).toBeNull();
	});
	it("tells a conversation already in front", () => {
		const heard = vi.fn();
		const off = onAskOpenRequest(heard);
		requestAskOpen("s-71c4", "a-3f07");
		expect(heard).toHaveBeenCalledTimes(1);
		off();
	});
});

describe("the dock's stale mark", () => {
	const row = (id: string, patch: Partial<PendingAsk> = {}): PendingAsk =>
		({ ask_id: id, created_at: 1, expires_at: 0, timeout_s: 900, urgent: false, status: "open",
			questions: [{ id: "q", question: "ship it?", options: [], multi: false, secret: false, persist: false }], ...patch }) as PendingAsk;

	it("counts ASKS, not the questions inside them", () => {
		const two = { ...row("a-3f07").questions![0], id: "q2" };
		render(<AskDock rows={[{ ...row("a-3f07"), questions: [row("x").questions![0], two] }]} onOpen={() => {}} />);
		expect(screen.getByText("1 question waiting")).toBeTruthy();
	});

	it("says may be out of date, stays visible, and still opens when pressed", () => {
		const open = vi.fn();
		render(<AskDock rows={[row("a-3f07")]} onOpen={open} stale />);
		expect(screen.getByText("may be out of date")).toBeTruthy();
		const dock = screen.getByTestId("ask-dock");
		expect(dock.getAttribute("aria-label")).toBe("1 question waiting. may be out of date");
		expect((dock as HTMLButtonElement).disabled).toBe(false);
		fireEvent.click(dock);
		expect(open).toHaveBeenCalledTimes(1);
	});

	it("does not claim staleness before the 6 s grace, and clears the instant it is live", () => {
		vi.useFakeTimers();
		const { result, rerender } = renderHook(({ off }) => useAskStale(off), { initialProps: { off: true } });
		expect(result.current).toBe(false);
		act(() => { vi.advanceTimersByTime(ASK_STALE_GRACE_MS - 1); });
		expect(result.current).toBe(false);
		act(() => { vi.advanceTimersByTime(1); });
		expect(result.current).toBe(true);
		rerender({ off: false });
		expect(result.current).toBe(false);
	});
});
